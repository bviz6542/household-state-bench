"""W5 release ACK after the existing real retract; no threshold/pose repair."""
from .workspace_transport import (apply_reach, held_update, grip_world,
                                  distance_gate, GRASP_LIMIT_M, RELEASE_LIMIT_M)


def actor_collision_ids(w):
    rows={}
    for uid in (0,1):
        obj=w.actor(uid).sim_obj
        row=dict(root_object_id=int(obj.object_id), link_object_ids_raw={}, native_links=[])
        try:
            row['link_object_ids_raw']={str(int(k)):int(v) for k,v in obj.link_object_ids.items()}
            row['native_links']=[dict(link_index=int(i),name=str(obj.get_link_name(i))) for i in obj.get_link_ids()]
        except Exception as error:row['metadata_read_error']=repr(error)
        rows[str(uid)]=row
    return rows


def support_rays_after_retract(w,key):
    """Original nine points/first filtered hit/ID/gap gates; retain ALL raw hits.

    Actor IDs are diagnostics only. No actor or unknown304 hit is filtered.
    """
    obj=w.items[key];box=obj.aabb
    points=[w.np.asarray(obj.transformation.transform_point(w.mn.Vector3(x,y,z)))
            for x in(box.min[0],box.max[0])for y in(box.min[1],box.max[1])for z in(box.min[2],box.max[2])]
    lo,hi=w.np.min(points,axis=0),w.np.max(points,axis=0)
    expected=int(w.desks['new_desk'].object_id);rows=[]
    for fx in(.1,.5,.9):
        for fz in(.1,.5,.9):
            origin=[float(lo[0]+fx*(hi[0]-lo[0])),float(lo[1]+.02),float(lo[2]+fz*(hi[2]-lo[2]))]
            raw=list(w.sim.cast_ray(w.hs.geo.Ray(w.mn.Vector3(origin),w.mn.Vector3(0,-1,0))).hits)
            hit_rows=[dict(native_id=int(h.object_id),ray_distance=float(h.ray_distance),
                           point=[float(v) for v in h.point],
                           included_by_original_filter=int(h.object_id)!=int(obj.object_id)and float(h.ray_distance)<=.20)
                      for h in raw]
            hits=[h for h in raw if int(h.object_id)!=int(obj.object_id)and float(h.ray_distance)<=.20]
            hit=hits[0]if hits else None;gap=float(lo[1]-hit.point[1])if hit else None
            ok=bool(hit and int(hit.object_id)==expected and -.01<=gap<=.03)
            rows.append(dict(origin=origin,expected_support_id=expected,actual_hit_id=int(hit.object_id)if hit else None,
                             object_bottom_minus_support_y_m=gap,verified=ok,all_native_hits=hit_rows))
    return dict(rays=rows,all_nine_verified=all(r['verified']for r in rows),
                current_actor_collision_ids=actor_collision_ids(w),actor_hits_filtered=False,
                force_contact_or_stability_validated=False)


def advance_release_retract(w,uid,key,job):
    """Called only for current reach_release/retract, with old live guards first."""
    if job.get('support_due_after_interval'):return False
    if job['phase']=='reach_release':
        reached=apply_reach(w,uid,job['reach']);held_update(w,uid,key,job)
        if not reached:return False
        obj=w.items[key];gm=w.grasp(uid)
        if not gm.is_grasped or int(gm.snap_idx)!=int(obj.object_id):raise RuntimeError('Wrong native release authority')
        grip_error=distance_gate(w.np.asarray(w.actor(uid).ee_transform(0).translation),grip_world(w,key),GRASP_LIMIT_M)
        root_error=distance_gate(w.np.asarray(obj.translation),w.destination_root(key),RELEASE_LIMIT_M)
        before=w.mn.Matrix4(obj.transformation);gm.desnap(force=True)
        if gm.is_grasped or w.holder(key)is not None:raise RuntimeError('Actual native release failed')
        desnap_delta=float(w.np.linalg.norm(w.np.asarray(obj.translation)-w.np.asarray(before.translation)))
        if desnap_delta>.005:raise RuntimeError('Native desnap moved object beyond bounded release')
        job['pending_release']=dict(native_id=int(obj.object_id),actor='human'if uid else'robot',
            desnap_tick=w.tick,desnap_native_time=float(w.sim.get_world_time()),grip_error_m=grip_error,
            initial_root_error_m=root_error,desnap_delta_m=desnap_delta,retract_steps=job['reach']['steps'])
        job.update(held=False,phase='retract')
        job['reach']['index']=0;job['reach']['previous_ee']=w.np.asarray(w.actor(uid).ee_transform(0).translation).copy()
        w.event('native_desnap_pending_retract_support',actor=job['pending_release']['actor'],item=key,
                native_id=int(obj.object_id),claim_retained=True,release_ACK=False,
                pending_release=dict(job['pending_release']),authored_pose_correction_m=0.)
        return False
    if job['phase']!='retract'or'pending_release'not in job:raise RuntimeError('Missing owned pending release/retract')
    if apply_reach(w,uid,job['reach'],reverse=True):
        job['support_due_after_interval']=True
        job['pending_release']['last_retract_command_tick']=w.tick
        job['pending_release']['last_retract_command_native_time']=float(w.sim.get_world_time())
    return False


def commit_release_after_actual_retract(w,uid,key,job):
    """One post-interval current check; failure retains job+claim and raw rays."""
    p=job['pending_release'];obj=w.items[key];gm=w.grasp(uid);actor='human'if uid else'robot'
    if (not job.get('support_due_after_interval')or job['phase']!='retract'
            or w.tick<=p['last_retract_command_tick']
            or float(w.sim.get_world_time())<=p['last_retract_command_native_time']
            or int(obj.object_id)!=p['native_id']
            or gm.is_grasped or w.holder(key)is not None):
        raise RuntimeError('Actual final retraction interval/same-ID release required before support ACK')
    claim=w.flow.claims.get(key)
    if not claim or claim['actor']!=actor or claim['native_id']!=p['native_id']or not claim['grasped']:
        raise RuntimeError('Same owned grasp claim must remain until post-retract support ACK')
    support=support_rays_after_retract(w,key)
    current_position=w.np.asarray(obj.translation,dtype=float)
    root_error=float(w.np.linalg.norm(current_position-w.destination_root(key)))
    official=bool(w.supported(obj,'new_desk'))
    row=dict(actor=actor,item=key,native_id=int(obj.object_id),phase='AFTER_ACTUAL_RETRACT',
        tick=w.tick,native_time=float(w.sim.get_world_time()),pending_release=dict(p),support=support,
        native_is_on_top=official,current_destination_root_error_m=root_error,
        destination_root_limit_m=RELEASE_LIMIT_M,authored_pose_correction_m=0.,release_ACK=False)
    w.release_support_records.append(row)
    w.write('post_retract_release_support.json',w.release_support_records)
    w.event('released_support_diagnostic',**row)
    if not support['all_nine_verified']:raise RuntimeError('Released object lacks fixed current nine-ray support after actual retract')
    distance_gate(current_position,w.destination_root(key),RELEASE_LIMIT_M)
    if not official:raise RuntimeError('Released object lacks current native is_on_top after actual retract')
    # No object setter, ray filtering, alternative target, extra motion or retry.
    w.last_placed[key]=current_position.copy()
    obs=w.observation();w.flow.ack_release(actor,key,int(obj.object_id),obs)
    row['release_ACK']=True;row['current_support']=obs['supports'][key]
    w.write('post_retract_release_support.json',w.release_support_records)
    w.event('release_ACK',actor=actor,item=key,native_id=int(obj.object_id),success=True,
        support=obs['supports'][key],position=current_position.tolist(),
        rotation_xyzw=list(obj.rotation.vector)+[obj.rotation.scalar],
        hand_grip_distance_m=p['grip_error_m'],root_anchor_error_m=root_error,
        desnap_delta_m=p['desnap_delta_m'],authored_pose_correction_m=0.,grasp_manager_empty=True,
        actual_retract_intervals=p['retract_steps'],all_support_diagnostic=row,
        placement_method='Bounded actual desnap then existing real retract then unchanged nine-ray/native support and membership ACK')
    job.pop('support_due_after_interval');job['done_after_interval']=True

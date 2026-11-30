"""Fixed public stove close-up geometry for operator-only fourth-source QA.

This is not a composite, model input or readability result. Native rendering and
rays are injected; only the setup pot plane/stations are read, never workflow.
"""
from copy import deepcopy
import math

from .dinner_fixed_bird_camera import validate_public_geometry, _projection_audit, _ray_audit


def build_stove_candidates(public_geometry):
    geometry=validate_public_geometry(public_geometry)
    stove=geometry['station_anchors']['stove'];counter=geometry['station_anchors']['input_counter']
    dx,dz=counter[0]-stove[0],counter[2]-stove[2]
    length=math.hypot(dx,dz)
    if length<1e-6:
        raise ValueError('Public stove-to-input-counter XZ direction must be nonzero')
    direction=(dx/length,dz/length);center=geometry['pot_contents_points'][0]
    return [dict(candidate=i*3+j,eye=[center[0]+direction[0]*distance,height,center[2]+direction[1]*distance],
                 target=list(center),up=[0.,1.,0.],mode='fixed_public_stove_operator_closeup',
                 setup_distance_m=distance,authored_world_eye_y_m=height)
            for i,distance in enumerate((.5,.9,1.4))for j,height in enumerate((1.8,2.,2.2))]


def select_stove_closeup(public_geometry, *, render_candidate, ray_hits,
                         min_contents_span_px=24.,padding_fraction=.04,candidate_image_sink=None):
    """Audit nine real 600×600 renders, retaining an immutable setup footprint.

    Global station/dining framing is deliberately not a close-up gate: those
    remain in the unchanged original bird source. Only the full nominal content
    plane padding/span and nine fixture rays gate this separate fourth source.
    """
    geometry=validate_public_geometry(public_geometry)
    minimum,padding=float(min_contents_span_px),float(padding_fraction)
    if not math.isfinite(minimum)or minimum<=0 or not math.isfinite(padding)or not 0<=padding<.4:
        raise ValueError('Finite positive pixel threshold and bounded padding required')
    rows=[];best=None
    for camera in build_stove_candidates(geometry):
        row=dict(camera=deepcopy(camera))
        try:
            image,metadata=render_candidate(deepcopy(camera))
            if candidate_image_sink is not None:
                row['operator_candidate_image']=candidate_image_sink(camera,image,metadata)
            if metadata.get('eye')!=camera['eye']or metadata.get('target')!=camera['target']:
                raise ValueError('Actual close-up eye/target metadata must match requested setup camera')
            if (metadata.get('width'),metadata.get('height'))!=(600,600):
                raise ValueError('Dedicated actual 600x600 close-up source required')
            if hasattr(image,'width')and(image.width,image.height)!=(600,600):
                raise ValueError('Actual close-up image dimensions disagree')
            full=_projection_audit(geometry,metadata,padding,minimum)
            projection={key:full[key]for key in ('pot_content_points','pot_plane_padded','pot_plane_span_px',
                                                'minimum_pot_plane_span_px','pot_span_engineering_gate')}
            rays=_ray_audit(geometry,camera['eye'],ray_hits)
            gates=dict(pot_plane_padded=projection['pot_plane_padded'],
                       minimum_contents_span=projection['pot_span_engineering_gate'],
                       all_nine_content_rays_clear=rays['all_nine_rays_clear'])
            failed=[key for key,value in gates.items()if not value]
            row.update(actual_camera=deepcopy(metadata),projection=projection,content_rays=rays,failed_gates=failed,
                       status='GEOMETRY_PASS_NOT_READABILITY_VALIDATION'if not failed else'REJECTED_GEOMETRY_OR_OCCLUSION')
            score=projection['minimum_pot_plane_span_px']
            if not failed and(best is None or score>best['score']):
                best=dict(score=score,camera=deepcopy(camera),metadata=deepcopy(metadata),image=image.copy()if hasattr(image,'copy')else image)
        except (ValueError,TypeError,KeyError,RuntimeError)as error:
            row.update(status='REJECTED_AUDIT_ERROR',error=type(error).__name__+': '+str(error))
        rows.append(row)
    audit=dict(schema='dinner_fixed_stove_operator_source_v1',operator_only=True,model_input=False,composite_created=False,
        status='GEOMETRY_SELECTED_READABILITY_UNVALIDATED'if best else'NOT_SELECTED_NO_CLOSEUP_SOURCE',
        selected_candidate=best['camera']['candidate']if best else None,candidate_count=len(rows),candidates=rows,
        public_setup_geometry=geometry,source_resolution=[600,600],authored_world_eye_heights_m=[1.8,2.,2.2],
        open_direction_source='normalizeXZ(public_input_counter-public_stove)',target_source='initial_public_pot_plane_center',
        footprint_frozen_after_setup=True,follow_pot_human_or_readiness=False,original_triplet_modified=False,
        native_source_view_count_when_selected=4,model_input_count_unchanged=3,
        candidate_pixels_override_geometry_failure=False,operator_candidate_images_recorded=candidate_image_sink is not None,
        min_contents_span_px=minimum,padding_fraction=padding,
        maximum_recorded_contents_min_span_px=max((r.get('projection',{}).get('minimum_pot_plane_span_px',0.)for r in rows),default=0.),
        geometry_pass_candidates=sum(r['status']=='GEOMETRY_PASS_NOT_READABILITY_VALIDATION'for r in rows),
        failed_gate_counts={key:sum(key in r.get('failed_gates',[])for r in rows)for key in (
            'pot_plane_padded','minimum_contents_span','all_nine_content_rays_clear')},
        native_readability_status='UNVALIDATED_REQUIRES_ORIGINAL_AND_ANY_FUTURE_COMPOSITE_PIXEL_REVIEW')
    return dict(camera={key:deepcopy(best['camera'][key])for key in ('eye','target')}if best else None,
                metadata=best['metadata']if best else None,image=best['image']if best else None,audit=audit)

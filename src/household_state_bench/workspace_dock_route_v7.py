"""Opt-in repair of the human dock approach; V6 goals and motions stay fixed."""
from .workspace_interdependent_v6 import InterdependentWorkspaceWorld


def human_dock_job(job, claims):
    if job:
        return job.get('type') == 'transport' and job.get('key') == 'usb_dock'
    # start_transport claims the object before publishing its job.
    return claims.get('usb_dock', {}).get('actor') == 'human'


def dock_approach(seat, center, grip_x, held):
    side = 1. if grip_x >= seat[0] else -1.
    return [seat[0] + side * .685, .18, center[2] + (-.625 if held else .625)]


def dock_destination_job(job, claims):
    # V6's original source pickup actually passed. Only its destination failed.
    return bool(job.get('held')) and human_dock_job(job, claims)


class DockRouteWorkspaceWorld(InterdependentWorkspaceWorld):
    VERSION = 'workspace_human_dock_route_v7b'
    PROFILE = 'benchmark/scenarios/workspace_relocation_v7/definition.json'
    PROTOCOL = 'benchmark/scenarios/workspace_relocation_v7/inference_protocol.json'
    VIEWER_TITLE = 'Workspace dock approach V7b | SCRIPTED REFERENCE'

    def route(self, uid, target):
        job = self.jobs.get(1, {})
        if uid != 1 or not dock_destination_job(job, self.flow.claims):
            return super().route(uid, target)
        held = bool(job.get('held'))
        station = 'new_desk' if held else 'old_desk'
        seat, center = self.seats[station], self.centers[station]
        grip_x = (self.destination_root('usb_dock')[0] - self.human_grips['usb_dock'][0]
                  if held else self.items['usb_dock'].transformation.transform_point(
                      self.mn.Vector3(self.human_grips['usb_dock']))[0])
        desired = self.np.asarray(dock_approach(seat, center, grip_x, held))
        actual = self.np.asarray(self.sim.pathfinder.snap_point(self.mn.Vector3(desired)))
        error = float(self.np.linalg.norm((actual - desired)[[0, 2]]))
        self.event('human_dock_hand_side_approach', station=station,
                   declared=desired.tolist(), actual=actual.tolist(), snap_error_m=error,
                   source='Same fixed hand-side rule as V6 laptop/keyboard/mouse')
        if not self.np.isfinite(actual).all() or error > .04:
            raise RuntimeError('Declared dock hand-side approach blocked')
        path = self.hs.ShortestPath()
        path.requested_start = self.sim.pathfinder.snap_point(self.actor(1).base_pos)
        path.requested_end = self.mn.Vector3(actual)
        if not self.sim.pathfinder.find_path(path):
            raise RuntimeError('No native dock hand-side route')
        return [self.np.asarray(x) for x in path.points][1:] or [actual]


class DockRouteReferenceWorld(DockRouteWorkspaceWorld):
    """Regression demonstration covers human Dock; capabilities are unchanged."""
    def _schedule_robot(self):
        if 0 in self.jobs:
            return
        options = self.flow.help_set(self.observation())
        priority = {'usb_cable': 0, 'keyboard': 1, 'mouse': 2, 'usb_dock': 3, 'laptop': 4}
        options.sort(key=lambda a: priority.get(a[1], 9) if len(a) > 1 else 9)
        for action in options:
            if action == ('WAIT',):
                break
            self.start_transport(0, action[1])
            break


def require_human_dock_coverage(world):
    releases = [e for e in world.events if e.get('type') == 'release_ACK' and e.get('success')]
    if not world.runtime_terminal() or not any(
            e['actor'] == 'human' and e['item'] == 'usb_dock' for e in releases):
        raise RuntimeError('V7 reference requires actual human Dock release and current terminal')

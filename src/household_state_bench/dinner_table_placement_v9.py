"""Pure shared-table placement candidates; no native state or actor policy.

The caller supplies current physical table/payload geometry and occupied or
reserved footprints, then validates actual navigation and placement reach.
Returned bounds are the payload's uninflated XZ AABB, suitable for reservation.
"""
import math
from numbers import Real


def _need(condition,message):
    if not condition:raise ValueError('Invalid dining-table geometry: '+message)


def _number(value,label):
    _need(not isinstance(value,bool)and isinstance(value,Real)and math.isfinite(value),label+' must be finite numeric')
    return float(value)


def _vector(value,size,label):
    _need(isinstance(value,(list,tuple))and len(value)==size,label+' must have '+str(size)+' coordinates')
    return tuple(_number(v,label)for v in value)


def _cross(origin,a,b):
    return (a[0]-origin[0])*(b[1]-origin[1])-(a[1]-origin[1])*(b[0]-origin[0])


def _hull(points):
    points=sorted(set(points));_need(len(points)>=3,'table footprint has fewer than three distinct points')
    chains=[]
    for values in (points,list(reversed(points))):
        chain=[]
        for point in values:
            while len(chain)>=2 and _cross(chain[-2],chain[-1],point)<=1e-12:chain.pop()
            chain.append(point)
        chains.append(chain[:-1])
    hull=chains[0]+chains[1]
    _need(len(hull)>=3,'table footprint is collinear or degenerate')
    return hull


def rotation_envelope_offsets(payload_world_offsets):
    """Eight cube offsets enclosing every rotation about the same object origin.

    Planning only: the caller must still check the actual released footprint.
    This does not cover origin translation or alter a native object's pose.
    """
    _need(isinstance(payload_world_offsets,(list,tuple))and len(payload_world_offsets)==8,'exactly eight payload corner offsets required')
    points=[_vector(p,3,'payload offset')for p in payload_world_offsets]
    radius=max(math.hypot(*point)for point in points)
    _need(math.isfinite(radius),'rotation envelope must have a finite radius')
    return [[x,y,z]for x in(-radius,radius)for y in(-radius,radius)for z in(-radius,radius)]


def table_candidates(table_world_corners,nominal_world,payload_world_offsets,occupied_world_bounds,*,margin_m=.012,grid_size=7):
    """Nominal plus a bounded grid, wholly inside the true convex XZ table hull.

    Each supplied corner is a three-vector; table and payload each need eight
    actual bounding-box corners. Payload offsets already include its current
    rotation. Occupied rectangles include both placed objects and other jobs'
    reservations. This function neither chooses an actor nor applies a pose.
    """
    margin=_number(margin_m,'margin');_need(margin>=0,'margin must be nonnegative')
    _need(type(grid_size)is int and 1<=grid_size<=7,'grid_size must be an integer from1 to7')
    _need(isinstance(table_world_corners,(list,tuple))and len(table_world_corners)==8,'exactly eight table corners required')
    _need(isinstance(payload_world_offsets,(list,tuple))and len(payload_world_offsets)==8,'exactly eight payload corner offsets required')
    table=[_vector(v,3,'table corner')for v in table_world_corners]
    offsets=[_vector(v,3,'payload offset')for v in payload_world_offsets]
    nominal=_vector(nominal_world,3,'nominal position');hull=_hull([(p[0],p[2])for p in table])
    _need(isinstance(occupied_world_bounds,(list,tuple)),'occupied footprints must be a list')
    occupied=[]
    for item in occupied_world_bounds:
        _need(isinstance(item,dict)and isinstance(item.get('key'),str)and item['key'],'occupied footprint needs a logical key')
        bounds=item.get('bounds');_need(isinstance(bounds,(list,tuple))and len(bounds)==2,'occupied bounds must have two XZ corners')
        lower,upper=(_vector(p,2,'occupied bound')for p in bounds)
        _need(all(a<=b for a,b in zip(lower,upper)),'occupied lower bounds exceed upper bounds')
        occupied.append((lower,upper))
    # Sample usable object-origin intervals, including their narrow edge strips.
    # The unchanged convex-hull test below still rejects rotated-table overhang.
    minimum=tuple(min(p[i]for p in hull)-min(p[axis]for p in offsets)+margin for i,axis in enumerate((0,2)))
    maximum=tuple(max(p[i]for p in hull)-max(p[axis]for p in offsets)-margin for i,axis in enumerate((0,2)))
    if any(lo>hi for lo,hi in zip(minimum,maximum)):return []
    axes=[[(lo+hi)/2]if grid_size==1 else[lo+(hi-lo)*i/(grid_size-1)for i in range(grid_size)]
          for lo,hi in zip(minimum,maximum)]
    centers=[(nominal[0],nominal[2])]+[(x,z)for z in axes[1]for x in axes[0]]
    edges=list(zip(hull,hull[1:]+hull[:1]));results=[];seen=set()
    for x,z in centers:
        points=[(x+offset[0],z+offset[2])for offset in offsets]
        inside=all(_cross(a,b,p)/math.hypot(b[0]-a[0],b[1]-a[1])>=margin-1e-10
                   for p in points for a,b in edges)
        if not inside:continue
        lower=tuple(min(p[i]for p in points)for i in range(2));upper=tuple(max(p[i]for p in points)for i in range(2))
        if any(not(upper[0]+margin<=lo[0]+1e-10 or hi[0]+margin<=lower[0]+1e-10
                   or upper[1]+margin<=lo[1]+1e-10 or hi[1]+margin<=lower[1]+1e-10)for lo,hi in occupied):continue
        key=(round(x,9),round(z,9))
        if key in seen:continue
        seen.add(key)
        results.append(dict(position=[x,nominal[1],z],footprint_bounds=[list(lower),list(upper)]))
    return results

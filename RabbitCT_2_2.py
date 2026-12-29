# -*- coding: utf-8 -*-
"""Rabbit CT 2.2 | 3D Slicer 5.12
Research tool for manually guided CT morphometry. One file, no installer.
R31 is an example, never used to define angles, locations or tissue classes.
Research use only. Check interpolated labels and estimated metal edges visually.
"""
import html, itertools, struct
import base64, copy, csv, hashlib, json, math, re, traceback, zipfile, zlib
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import qt, slicer, vtk

VER="2.2"
METHOD="RCT-4.1"
# Keep the raw 2.x schema. Automatic assignments are derived, never written into manual contours.
PREFIX="RCT20."
PREV_PREFIX="RCT18."

MAIN,UPPER=1000,3000
MARGIN,SCREW_MM=0.3,2.0
LINE_NAMES=dict(axis="Ось кости",fracture="Перелом",screw1="Винт 1",screw2="Винт 2")
EN=dict(axis="Bone axis",fracture="Fracture line",screw1="Screw 1",screw2="Screw 2")
COL={'ROI':'#15e6a3','Metal':'#fc3034','Cortex':'#6aaaff','CallusROI':'#ff964a','Uncertain':'#ed75ff','Guard':'#ff709a','BV':'#ffcf41'}
TITLES=dict(ROI='Граница ROI',Metal='Металл',Cortex='Кортикал',CallusROI='Мозоль вручную',Uncertain='Неясно')
COL.update(AutoCallusBV='#ffdc36')
COLOURS={k:tuple(int(c[j:j+2],16)/255 for j in (1,3,5)) for k,c in COL.items()}
COLOURS.update(TV=(.1,.85,.53),Screw_1=(1.,.51,.19),Screw_2=(1.,.35,.17))
PROTOCOL=dict(version=METHOD,centre="fracture midpoint",
    ct_units="native, not assumed HU",low=MAIN,metal_default_ge=UPPER,metal_scope="ROI only. Local context for automatic edge distances is read-only.",
    plate_mm=MARGIN,screw_mm=SCREW_MM,plate_rule="Euclidean from voxel centres outside automatically assigned screws",
    screw_rule="Union of distances to CT screw voxel cells and finite segment including endpoints. Capped axially at 2 mm past either manually indicated end. No additional plate offset on screws.",
    screw_approximation="CT>=3000 corrected inside ROI, constrained to finite shaft component with estimated width. No supplied diameter. Not an exact implant model.",
    bone="retained TV at or above native threshold; removed metal re-enters if eligible",sensitivity=[900,1000,1100],
    interpolation="vtkITK morphological contour interpolator, independent layers, between neighbouring manual anchors",scope="experimental. No tissue age inference.")

class PolygonIssue(ValueError):
    def __init__(self,title,indices,advice,duplicate=False):
        super().__init__(title+". "+advice)
        self.ids=list(indices)


def require(ok, message):
    if not ok:
        raise ValueError(message)

def exclusion_metrics(a):
    """Derive volumes from integer counts, including for previously exported 1.3 JSON."""
    outer, tv = a["outer_n"], a["TV_n"]
    parts = {"metal_removed": a["removed_metal_n"],
             "margin_extra": a["removed_margin_only_n"],
             "screws_extra": a["removed_screws_extra_n"]}
    counts = [outer, tv, *parts.values()]
    require(all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x >= 0 for x in counts)
            and outer > 0 and 0 < tv <= outer, "Проверьте число вокселей внутри контуров и в TV.")
    removed = outer - tv
    require(sum(parts.values()) == removed,
            "Исключения и итоговая TV не совпадают с исходным объёмом. Проверьте отчёт.")
    vv = float(a["voxel_mm3"])
    require(np.isfinite(vv) and vv > 0, "Некорректный объём вокселя.")
    m = dict(outer_mm3=outer*vv, excluded_vox=removed, excluded_mm3=removed*vv,
             excluded_pct=100.0*removed/outer, retained_pct=100.0*tv/outer)
    for label, amount in parts.items():
        m[label+"_mm3"] = amount*vv
        m[label+"_pct"] = 100.0*amount/outer
    return m

def digest(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def geometry(vol):
    require(vol is not None and vol.GetImageData() is not None, "Выберите исходную КТ.")
    img = vol.GetImageData()
    require(img.GetNumberOfScalarComponents()==1 and min(img.GetDimensions())>1,
            "Нужен один трёхмерный скалярный том.")
    require(not any(img.GetExtent()[::2]), "Для этой версии нужен том с началом индексов IJK в нуле.")
    m = vtk.vtkMatrix4x4()
    vol.GetIJKToRASMatrix(m)
    aff = slicer.util.arrayFromVTKMatrix(m)
    tr = vol.GetParentTransformNode()
    if tr:
        t = vtk.vtkMatrix4x4()
        require(slicer.vtkMRMLTransformNode.GetMatrixTransformBetweenNodes(tr,None,t),
                "Обнаружена нелинейная трансформация. Используйте исходную КТ.")
        aff = slicer.util.arrayFromVTKMatrix(t) @ aff
    gram = aff[:3,:3].T @ aff[:3,:3]
    spacing = np.array(vol.GetSpacing())
    require(np.isfinite(aff).all() and np.min(spacing)>0 and
            np.allclose(gram, np.diag(spacing**2), rtol=1e-5,atol=1.e-7),
            "Обнаружены сдвиг осей или изменение масштаба. Нужна исходная геометрия.")
    return aff

ROI_CHOICES=('fracture','axis')
MODE_NAMES={'fracture':'Линия перелома','axis':'Ось кости'}
DEFAULT_HALF_MM=2.0

def half_width(state):
    h=float(state.get('half_mm',DEFAULT_HALF_MM))
    require(np.isfinite(h) and .05<=h<=100.,'Отступ должен быть от 0,05 до 100 мм.')
    return h

def orient_mode(state):
    mode=state.get('roi_mode','fracture')
    require(mode in ROI_CHOICES,"Неизвестная ориентация ROI.")
    return mode

def last_plane(state):
    # A multiple of four keeps both boundaries, the centre and half-way levels exact.
    return 4*max(1,int(math.ceil(half_width(state)*2-1.e-10)))

def level_mm(state,index):
    end=last_plane(state)
    return (index-end//2)*half_width(state)/(end//2)

def levels_mm(state):
    return np.linspace(-half_width(state),half_width(state),last_plane(state)+1)

def mmstr(x):
    return f"{x:.4f}".rstrip('0').rstrip('.').replace('.',',')

def slab_name(state):
    return MODE_NAMES[orient_mode(state)]+' · ±'+mmstr(half_width(state))+' мм'

def roi_id(state):
    return orient_mode(state)+'_'+format(half_width(state),'.2f')

def roi_ready(state):
    return 0 in state['roi'] and last_plane(state) in state['roi']

def set_slab(state,mode,h):
    """The polygon coordinates belong to exactly one physical frame.
    A change of frame opens an independent set of outlines. Tissue labels live
    on the unchanged CT grid. Switching back restores the previous outlines.
    """
    before=roi_id(state)
    state['roi_mode']=mode
    state['half_mm']=round(float(h),2)
    after=roi_id(state)
    if before==after:return
    cache=state.setdefault('otherContours',{})
    if state['roi']:
        cache[before]={key:state[key] for key in ('roi','autoR','islands')}
    entry=cache.pop(after,None)
    if entry:
        state.update(entry)
    else:
        state.update(roi={},autoR=[],islands={})

def protocol_for(state):
    mode=orient_mode(state)
    c,B=axes(state)
    return dict(PROTOCOL,slab_half_mm=half_width(state),slab_width_mm=2*half_width(state),
                roi_mode=mode,roi_key=roi_id(state),plane_count=last_plane(state)+1,
                step_mm=level_mm(state,1)-level_mm(state,0),
                plane_normal_ras=B[:,2].tolist(),centre_ras_mm=c.tolist(),
                bone_axis_ras=bone_axis(state).tolist(),
                construction=('Plane contains the fracture line. Its normal is the bone direction projected perpendicular to that line. Offsets measured perpendicular to the plane.'
                              if mode=='fracture' else 'Plane through the fracture midpoint perpendicular to the bone axis. Offsets along the bone axis.'),
                outer="Signed distances between polygon levels along the ROI normal. Optional vtkITK morphological interpolation for missing levels.")

def bone_axis(state):
    a=np.asarray(state['lines']['axis'],float)
    v=unit(a[1]-a[0])
    if state.get('normal') is not None and v@state['normal']<0:v=-v
    return v

def frame(axis,fracture,mode='fracture'):
    # Two points alone do not define a 3-D plane. Resolve the free rotation using
    # the measured diaphyseal axis. Reversing the fracture endpoints has no effect.
    v=axis[1]-axis[0]
    require(np.linalg.norm(v)>.1,'Разнесите точки оси кости вдоль диафиза.')
    require(np.linalg.norm(fracture[1]-fracture[0])>.1,'Укажите два разных конца линии перелома.')
    n=unit(v)
    if mode=='fracture':
        f=unit(fracture[1]-fracture[0])
        projected=n-(n@f)*f
        require(np.linalg.norm(projected)>1.e-5,
                'Линия перелома параллельна оси. Уточните линию или выберите «Ось кости».')
        n=unit(projected)
    return fracture.mean(axis=0),plane_basis(n)

def check_polygon(p, title):
    def det(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    n=len(p)
    require(n>=3,"Поставьте хотя бы три точки.")
    for i in range(n-1):
        js=np.flatnonzero(np.linalg.norm(p[i+1:]-p[i],axis=1)<=1e-4)
        if len(js):
            j=i+1+int(js[0])
            advice=("Уберите последнюю точку. Концы соединяются сами." if i==0 and j==n-1 else
                    f"Передвиньте точку или уберите повтор № {j+1}.")
            raise PolygonIssue(title,(i,j),f"Точки № {i+1} и № {j+1} совпали. "+advice,True)
    nxt=np.roll(p,-1,axis=0)
    for i,(a,b) in enumerate(zip(p,nxt)):
        prev=p[i-1]
        if abs(det(prev,a,b))<1e-9 and (prev-a)@(b-a)>0:
            raise PolygonIssue(title,[i],f"Линия возвращается по тому же краю. Передвиньте точку № {i+1}.")
        for j in range(i+2,n):
            if i==0 and j==n-1: continue
            c,d=p[j],nxt[j]
            if ((max(a[0],b[0])<min(c[0],d[0]) or max(c[0],d[0])<min(a[0],b[0])) or
                (max(a[1],b[1])<min(c[1],d[1]) or max(c[1],d[1])<min(a[1],b[1]))): continue
            if det(a,b,c)*det(a,b,d)<=0 and det(c,d,a)*det(c,d,b)<=0:
                ids=(i,(i+1)%n,j,(j+1)%n)
                raise PolygonIssue(title,ids,"Пересечение отрезков № {}–{} и № {}–{}. Передвиньте отмеченные точки.".format(*(k+1 for k in ids)))
    if abs(np.sum(p[:,0]*nxt[:,1]-p[:,1]*nxt[:,0]))<=1e-5:
        raise PolygonIssue(title,[0,1,2],"Все точки на одной линии. Обведите область по краю.")

def signed_distance(xy, poly):
    # Positive in polygon, negative outside. Exact distance to the finite edges.
    x,y = xy.T
    best = np.full(x.shape,np.inf)
    inside = np.zeros(x.shape,bool)
    for (a,b),(c,d) in zip(poly,np.roll(poly,-1,axis=0)):
        dx,dy = c-a, d-b
        t = np.clip(((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy),0.,1.)
        best = np.minimum(best,(x-a-t*dx)**2+(y-b-t*dy)**2)
        if dy != 0:
            inside ^= ((b>y)!=(d>y)) & (x < (y-b)*dx/dy+a)
    return np.where(inside,1.,-1.) * np.sqrt(best)

def read_mask(seg, sid, vol):
    return slicer.util.arrayFromSegmentBinaryLabelmap(seg,sid,vol).astype(bool)


def sid_for(seg,name):
    x=seg.GetSegmentation()
    ids=[x.GetNthSegmentID(i) for i in range(x.GetNumberOfSegments())]
    ids=[sid for sid in ids if x.GetSegment(sid).GetName()==name]
    require(len(ids)==1, f"В {seg.GetName()} нужен один сегмент «{name}».")
    return ids[0]


def create_seg(vol,name):
    seg=slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode",name)
    seg.SetAndObserveTransformNodeID(vol.GetTransformNodeID())
    seg.SetReferenceImageGeometryParameterFromVolumeNode(vol)
    seg.CreateDefaultDisplayNodes()
    return seg


def add_mask(seg, vol, key, a):
    data=seg.GetSegmentation()
    sid=data.AddEmptySegment("",key)
    require(bool(sid),"Slicer не создал сегмент.")
    data.GetSegment(sid).SetColor(*COLOURS[key])
    if a.any():
        slicer.util.updateSegmentBinaryLabelmapFromArray(a.astype(np.uint8,copy=False),seg,sid,vol)
    return sid


CAL_VERSION = "RCT-C2"
CAL_RAW = ("CallusROI", "Cortex", "Uncertain")
COLOURS.update(CallusROI=(1.,.34,.08), Cortex=(.39,.65,1.), Uncertain=(.85,.32,1.),
               ManualCallusTV=(1.,.71,.15), ManualCallusBV=(1.,.49,.12),
               CallusBV=(1.,.52,.14), UncertainBV=(.85,.32,1.))
CAL_SPEC = dict(
    version=CAL_VERSION, scope="Exploratory residual mineralized volume. No inference of tissue age.",
    annotation="Only cortex needs a tissue label. CallusROI is optional, stored separately for provenance.",
    priority="Uncertain first, Cortex second, then callus. All tissue classes in BV only.",
    ManualCallusTV="TV AND CallusROI AND NOT (Uncertain OR Cortex)",
    ManualCallusBV="ManualCallusTV AND BV",
    AutoCallusBV="BV AND NOT (Uncertain OR Cortex OR CallusROI)",
    CallusBV="BV AND NOT (Uncertain OR Cortex) = ManualCallusBV OR AutoCallusBV",
    UncertainBV="Uncertain AND BV",secondary_thresholds="Reapply threshold to fixed TV and labels.")


def view_basis(state):
    # The CT panes and slice numbers follow the bone even if the ROI is oblique.
    return plane_basis(bone_axis(state))

def plane_basis(n):
    e=np.array([-1.,0.,0.]) if abs(n[0])<.92 else np.array([0.,-1.,0.])
    u=unit(e-n*(e@n))
    return np.column_stack([u,np.cross(n,u),n])

def native_plan(aff, center, basis, tv, start_ijk=(0,0,0)):
    """Order native CT planes by the signed coordinate along the bone.
    Every retained voxel belongs to exactly one plane, even for an oblique axis.
    This only determines the edit views, never the physical limits of TV.
    """
    axes=aff[:3,:3]/np.linalg.norm(aff[:3,:3],axis=0)
    cos=axes.T@basis[:,2]
    i=int(np.argmax(np.abs(cos)))
    normal=axes[:,i]*np.sign(cos[i])
    right=basis[:,0]-normal*(basis[:,0]@normal)
    right/=np.linalg.norm(right)
    orient=np.column_stack([right,np.cross(normal,right),normal])
    inv=np.linalg.inv(aff)
    intercept=(inv[:3,:3]@center+inv[:3,3])[i]
    rate=(inv[:3,:3]@basis[:,2])[i]
    counts=np.count_nonzero(tv,axis=tuple(d for d in range(3) if d!=2-i))
    ids=np.flatnonzero(counts)
    if rate<0: ids=ids[::-1]
    require(len(ids)>0, "В TV нет срезов.")
    rows=[]
    for j in ids:
        index=int(j+start_ijk[i])
        z=float((index-intercept)/rate)
        rows.append(dict(index=index, axis_intersection_mm=z, TV_n=int(counts[j])))
    return dict(axis_ijk="IJK"[i], dimension=i, rotation=orient.tolist(), slices=rows)


def tissue_masks(bv,raw):
    """Single rule for the two editors, preview, quantitative analysis and export."""
    unsure=bv & raw['Uncertain']
    cortex=bv & raw['Cortex'] & ~unsure
    callus=bv & ~(unsure | cortex)
    manual=callus & raw['CallusROI']
    return dict(Cortex=cortex, UncertainBV=unsure, CallusBV=callus,
                ManualCallusBV=manual, AutoCallusBV=callus & ~manual)


def callus_measure(a,tv,bv,raw,voxel_mm3):
    """Only mineralized tissue in retained TV can receive an automatic label."""
    vv=float(voxel_mm3)
    require(a.ndim==3 and np.isfinite(vv) and vv>0, "Проверьте геометрию КТ.")
    for mask in (tv,bv)+tuple(raw[k] for k in CAL_RAW):
        require(mask.shape==a.shape and mask.dtype==np.bool_, "Проверьте сетку и тип масок.")
    nt,nb=count(tv),count(bv)
    require(nt and np.array_equal(tv & (a>=MAIN),bv),"Маска BV не совпадает с текущей КТ.")
    p=tissue_masks(bv,raw)
    cortexTV=tv & raw['Cortex'] & ~raw['Uncertain']
    p['ManualCallusTV']=tv & raw['CallusROI'] & ~(raw['Cortex']|raw['Uncertain'])
    p['Uncertain']=raw['Uncertain'] & tv
    overlap=raw['Cortex'] & raw['CallusROI']
    stats=dict(state='MEASURED' if nb else 'EMPTY_BV',method=CAL_VERSION+' / '+METHOD,
               TwinBV_n=count(bv & overlap),CallusROI_Cortex_overlap_in_TV_n=count(tv & overlap),
               CortexTV_n=count(cortexTV),Cortex_below_threshold_n=count(cortexTV & ~bv),
               ManualCallus_below_threshold_n=count(p['ManualCallusTV'] & ~bv),
               Unlabelled_below_threshold_n=count(tv & ~bv & ~(raw['Cortex']|raw['Uncertain']|raw['CallusROI'])))
    for key,mask in p.items():
        name={'Cortex':'CortexMarkedBV','Uncertain':'UncertainTV'}.get(key,key)
        n=count(mask)
        stats[name+'_n']=n
        stats[name+'_mm3']=n*vv
        stats[name+'_over_TV_pct']=100*n/nt
        if name.endswith('BV'):stats[name+'_over_BV_pct']=100*n/nb if nb else None
    require(count(p['CallusBV'])+count(p['Cortex'])+count(p['UncertainBV'])==nb and
            np.array_equal(bv,p['CallusBV']|p['Cortex']|p['UncertainBV']) and
            np.array_equal(p['CallusBV'],p['ManualCallusBV']|p['AutoCallusBV']) and
            not (p['ManualCallusBV']&p['AutoCallusBV']).any(),"Нарушена сумма классов BV.")
    for low in (900,1100):
        n=count(tv & (a>=low) & ~(raw['Cortex']|raw['Uncertain']))
        stats[f"CallusBV_{low}_mm3"]=n*vv
        stats[f"CallusBV_{low}_over_TV_pct"]=100*n/nt
    flags=[]
    if nb and not p['Cortex'].any():flags.append("В BV пока нет кортикала. Оценка мозоли предварительная.")
    if p['UncertainBV'].any():flags.append("Метка «Неясно» учтена отдельно в BV.")
    if (bv & (a>=UPPER)).any():flags.append(f"В BV после правки металла осталось {count(bv & (a>=UPPER))} вокс. ≥{UPPER}.")
    stats['flags']=flags
    return p,stats


def interpolate_pair(a,b,gap):
    """Slicer's Fill between slices backend, one segment and a pair of anchor planes."""
    import vtkITK
    from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
    require(gap>=2 and a.any() and b.any(),"Нужны два непустых опорных среза с промежутком.")
    q=np.argwhere(a|b)
    box=tuple(slice(max(0,int(lo)-3),int(hi)+4) for lo,hi in zip(q.min(0),q.max(0)))
    shape=a[box].shape
    stack=np.zeros((gap+3,*shape),np.uint16)
    stack[1],stack[-2]=a[box],b[box]
    im=vtk.vtkImageData()
    im.SetDimensions(*stack.shape[::-1])
    im.GetPointData().SetScalars(numpy_to_vtk(stack.reshape(-1),deep=True))
    f=vtkITK.vtkITKMorphologicalContourInterpolator()
    f.SetAxis(2)
    f.SetInputData(im)
    f.Update()
    result=vtk_to_numpy(f.GetOutput().GetPointData().GetScalars()).reshape(stack.shape)>0
    return box,result[2:-2].copy()

def unit(v):
    require(np.linalg.norm(v)>1e-8,"Две точки совпали. Раздвиньте их.")
    return v/np.linalg.norm(v)

def axes(state):
    lines=state["lines"]
    require(all(len(lines[l])==2 for l in ['axis','fracture']),"Отметьте ось кости и линию перелома двумя точками.")
    a=np.asarray(lines['axis'])
    if state.get('normal') is not None and (a[1]-a[0])@state["normal"]<0:
        a=a[::-1]
    return frame(a,np.asarray(lines['fracture']),orient_mode(state))

def world(p,A):return np.asarray(p)@A[:3,:3].T+A[:3,3]
def count(a):return int(np.count_nonzero(a))
def plane(a,dim,k):return np.moveaxis(a,2-dim,0)[k]
def nonempty(mask):return np.flatnonzero(mask).astype(np.int32)
def expand(indices,shape):
    a=np.zeros(shape,bool)
    a.ravel()[indices]=1
    return a

def embed(local,box,shape):
    a=np.zeros(shape,bool)
    a[box]=local
    return a

def bounded(xyz,A,shape,margin):
    p=world(xyz,np.linalg.inv(A))
    pad=np.ceil(margin/np.linalg.norm(A[:3,:3],axis=0)).astype(int)+2
    lo=np.maximum(0,np.floor(p.min(0)).astype(int)-pad)
    hi=np.minimum(shape[::-1],np.ceil(p.max(0)).astype(int)+pad+1)
    require(np.all(hi>lo) and np.prod(hi-lo)<14000000,"Проверьте положение линий на томе.")
    return tuple(slice(int(l),int(h)) for l,h in zip(lo[::-1],hi[::-1]))

def grid_world(box,A):
    ids=np.indices(tuple(x.stop-x.start for x in box),dtype=np.int32).reshape(3,-1).T
    return world((ids+[x.start for x in box])[:,::-1],A)

def outer(state,A,shape):
    # With all five legacy levels this reproduces the 1.7 outer ROI at native voxel centres.
    c,B=axes(state)
    STEPS=last_plane(state)
    Z=levels_mm(state)
    h=half_width(state)
    poly=state['roi']
    require(0 in poly and STEPS in poly,"Обведите оба крайних среза ROI. В середине добавьте срезы по необходимости.")
    levels=sorted(poly)
    xyz=[]
    for i in levels:
        p=poly[i]
        check_polygon(p,f"ROI {Z[i]:+g} мм")
        xyz.append(c+p@B[:,:2].T+Z[i]*B[:,2])
    xyz=np.vstack(xyz)
    ijk=world(xyz,np.linalg.inv(A))
    require(np.all(ijk>=0) and np.all(ijk<=np.array(shape[::-1])-1),"Контур выходит за пределы КТ.")
    box=bounded(xyz,A,shape,SCREW_MM)
    q=(grid_world(box,A)-c)@B
    z=q[:,2]
    base=np.zeros(z.size,bool)
    use=(z>=-h-1e-7)&(z<=h+1e-7)
    for i,j in zip(levels,levels[1:]):
        ids=use&(z>=Z[i]-1.e-7)&(z<Z[j]+(1.e-7 if j==STEPS else -1.e-7))
        if not ids.any():continue
        xy=q[ids,:2]
        t=np.clip((z[ids]-Z[i])/(Z[j]-Z[i]),0,1)
        base[ids]=(1-t)*signed_distance(xy,poly[i])+t*signed_distance(xy,poly[j])>=-1.e-7
    base=base.reshape(tuple(s.stop-s.start for s in box))
    require(base.any(),"Внутри ROI пока нет вокселей.")
    return box,base,c,B

def metric_dilate(mask,spacing,radius,cells):
    # For box-shaped voxels reduce each axis distance by the corresponding half width.
    if not mask.any():return np.zeros_like(mask,bool)
    step=np.asarray(spacing,float)
    if not cells:return ndi.distance_transform_edt(~mask,sampling=step)<=radius+1e-7
    bounds=np.floor(radius/step+.5+1e-7).astype(int)
    require(max(bounds)<=90,"Слишком мелкая сетка для выбранного объёма.")
    # Exact separable Euclidean offset to voxel faces, edges and corners; no spherical rounding of voxel counts.
    active=np.argwhere(mask)
    out=np.zeros_like(mask)
    for k in range(-bounds[0],bounds[0]+1):
        dk=max(0,abs(k)-.5)*step[0]
        for j in range(-bounds[1],bounds[1]+1):
            rem=radius**2-dk**2-(max(0,abs(j)-.5)*step[1])**2
            if rem< -1.e-9:continue
            n=int(np.floor(np.sqrt(max(0.,rem))/step[2]+.5+1.e-7))
            z,y,x=active.T
            z=z+k
            y=y+j
            ok=(z>=0)&(z<mask.shape[0])&(y>=0)&(y<mask.shape[1])
            if not ok.any():continue
            z,y,x=z[ok],y[ok],x[ok]
            for i in range(-n,n+1):out[z,y,np.clip(x+i,0,mask.shape[2]-1)]=True
    return out

def screw_shape(metal,A,box,line):
    pts=np.argwhere(metal)
    mh=np.zeros_like(metal,bool)
    a,b=np.asarray(line)
    length=float(np.linalg.norm(b-a))
    require(length>0.1,"Поставьте две разные точки винта.")
    v=(b-a)/length
    step=np.linalg.norm(A[:3,:3],axis=0)
    d=world((pts+[s.start for s in box])[:,::-1],A)-a
    t=d@v
    r=np.linalg.norm(d-np.outer(t,v),axis=1)
    middle=(t>=length*.25)&(t<=length*.75)&(r<=length*.32)
    equivalent=np.sqrt(count(middle)*np.prod(step)/(.5*length*np.pi))
    bound=max(1.5*step.min(),min(.35*length,1.18*equivalent+.5*step.min()))
    use=(r<=bound)&(t>=0)&(t<=length)
    mh[tuple(pts[use].T)]=True
    # Prefer the connected shaft that runs along the specified segment.
    lab,num=ndi.label(mh,np.ones((3,3,3),bool))
    if num:
        ids=lab[tuple(pts.T)]
        score=np.bincount(ids,weights=np.where(middle,4.,1.)/(1.+r*r))
        mh=lab==(1+int(np.argmax(score[1:])))
    else:mh[:]=False
    detail=dict(length_mm=length,automatic_radius_limit_mm=float(bound),edge_voxels=count(mh),middle_voxels=count(middle))
    return mh,detail

def screw_guard(shape,xyz,spacing,line):
    a,b=np.asarray(line)
    v=unit(b-a)
    L=np.linalg.norm(b-a)
    t=(xyz-a)@v
    delta=xyz-a-np.outer(t.clip(0,L),v)
    centre=np.einsum('ij,ij->i',delta,delta)<=SCREW_MM**2+1.e-7
    physical=metric_dilate(shape,spacing,SCREW_MM,True).ravel()
    return ((centre|physical)&(t>=-SCREW_MM-1.e-7)&(t<=L+SCREW_MM+1.e-7)).reshape(shape.shape)

def measure(state,data,A,baseInfo=None,preview=False):
    sh=data.shape
    box,base,c,B=baseInfo if baseInfo else outer(state,A,sh)
    lines=state["lines"]
    for k in ('screw1','screw2'):require(len(lines[k])==2,'Отметьте обе точки. '+LINE_NAMES[k])
    ends=np.array(lines["screw1"]+lines["screw2"],float)
    require(np.all(world(ends,np.linalg.inv(A))>=0) and np.all(world(ends,np.linalg.inv(A))<=np.array(sh[::-1])-1),"Одна из точек винта выходит за поле КТ.")
    # Extra CT context is sampled only to identify the two shafts and edges whose margins can reach the ROI.
    pad=bounded(np.vstack([ends,world(np.array([[t.start for t in box],[t.stop-1 for t in box]])[:,::-1],A)]),A,sh,3.)
    inner=tuple(slice(s.start-p.start,s.stop-p.start) for s,p in zip(box,pad))
    local=data[box]
    m=data[pad]>=UPPER
    for key,add in (('metalOff',False),('metalOn',True)):
        idx=state[key]
        if len(idx):
            sel=np.column_stack(np.unravel_index(idx,sh))-[s.start for s in pad]
            sel=sel[((sel>=0)&(sel<m.shape)).all(axis=1)]
            m[tuple(sel.T)]=add
    step=np.linalg.norm(A[:3,:3],axis=0)[::-1]
    xyz=grid_world(box,A)
    merged=np.zeros_like(base)
    bands=np.zeros_like(base)
    details=[]
    warnings=[]
    for i in (1,2):
        line=lines['screw'+str(i)]
        shape,detail=screw_shape(m,A,pad,line)
        band=screw_guard(shape[inner],xyz,step,line)
        detail['overlap_roi_voxels']=count(base & band)
        details.append(detail)
        if not detail['edge_voxels'] or not detail['middle_voxels']:
            warnings.append(f"Винт {i}. Край плохо виден на КТ. Отступ по отмеченной линии может быть недостаточным.")
        merged|=shape[inner]
        bands|=band
    plate=metric_dilate(m[inner]&~merged,step,MARGIN,False)
    metal=m[inner]&base
    tv=base&~(m[inner]|plate|bands)
    if preview:
        return box,dict(ROI=base,TV=tv,BV=tv&(local>=MAIN),Metal=metal,Guard=bands&base),{}
    require(tv.any(),"Вся ROI исключена. Уточните линии и границу области.")
    require(np.isfinite(local[base]).all(),"Проверьте интенсивность КТ.")
    bv=tv&(local>=MAIN)
    vv=abs(float(np.linalg.det(A[:3,:3])))
    metrics=dict(outer_n=count(base),TV_n=count(tv),BV_n=count(bv),voxel_mm3=vv,TV_mm3=count(tv)*vv,BV_mm3=count(bv)*vv,
        BVTV_pct=100*count(bv)/count(tv),removed_metal_n=count(metal),removed_margin_only_n=count(base&plate&~metal),
        removed_screws_extra_n=count(base&bands&~(metal|plate)),restored_to_BV_n=count(bv&(local>=UPPER)),
        screws=details,center_ras_mm=c.tolist(),unit_axis=bone_axis(state).tolist(),roi_normal=B[:,2].tolist(),flags=warnings)
    metrics.update(exclusion_metrics(metrics))
    for t in (900,1000,1100):metrics['pct_'+str(t)]=100*count(tv&(local>=t))/count(tv)
    if not bv.any():warnings.append("Внутри TV нет кости при пороге 1000.")
    return box,dict(ROI=base,TV=tv,BV=bv,Metal=metal,Guard=bands&base),metrics

def raster(poly,shape):
    # Scan-convert at voxel centres, using the even-odd rule.
    out=np.zeros(shape,bool)
    x,y=np.asarray(poly,float).T
    u,v=np.roll(x,-1),np.roll(y,-1)
    for j in range(max(int(np.ceil(y.min())),0),min(shape[0],int(np.floor(y.max()))+1)):
        mask=(y>j)!=(v>j)
        cuts=np.sort(x[mask]+(j-y[mask])*(u[mask]-x[mask])/(v[mask]-y[mask]))
        for l,r in zip(cuts[::2],cuts[1::2]):
            out[j,max(int(np.ceil(l)),0):max(0,int(np.ceil(r)))]=True
    return out

def rings(mask):
    """Trace all voxel edges and holes. The integer centres rasterize back losslessly."""
    edges={}
    def add(a,b):edges.setdefault(a,[]).append(b)
    pad=np.pad(mask.astype(bool),1)
    for yy,xx in np.argwhere(mask&~(pad[1:-1,:-2]&pad[1:-1,2:]&pad[2:,1:-1]&pad[:-2,1:-1])):
        x,y=int(xx),int(yy)
        if not pad[y,x+1]:add((x,y),(x+1,y))
        if not pad[y+1,x+2]:add((x+1,y),(x+1,y+1))
        if not pad[y+2,x+1]:add((x+1,y+1),(x,y+1))
        if not pad[y+1,x]:add((x,y+1),(x,y))
    paths=[]
    while edges:
        start=next(iter(edges))
        seq=[start]
        while True:
            p=seq[-1]
            opts=edges[p]
            if len(opts)>1 and len(seq)>1:
                a,b=p[0]-seq[-2][0],p[1]-seq[-2][1]
                q=max(opts,key=lambda e:a*(e[1]-p[1])-b*(e[0]-p[0]))
            else:q=opts[0]
            opts.remove(q)
            if not opts:del edges[p]
            if q==start:break
            seq.append(q)
        ar=np.array(seq,float)-.5
        v=ar-np.roll(ar,1,axis=0)
        paths.append(ar[np.any(v!=np.roll(v,-1,axis=0),axis=1)])
    return sorted(paths,key=lambda p:-abs(np.sum(p[:,0]*np.roll(p[:,1],1)-p[:,1]*np.roll(p[:,0],1))))

def shorten(p,epsilon):
    if len(p)<3:return p
    v=p[-1]-p[0]
    t=np.clip((p-p[0])@v/max(float(v@v),1e-14),0.,1.)
    distance=np.linalg.norm(p-p[0]-t[:,None]*v,axis=1)
    i=int(distance.argmax())
    if distance[i]<=epsilon or i==0 or i==len(p)-1:return p[[0,-1]]
    return np.vstack([shorten(p[:i+1],epsilon)[:-1],shorten(p[i:],epsilon)])

def simplify(p,eps=.46):
    if len(p)<6 or len(p)>2200:return p
    i=int(np.argmax(np.linalg.norm(p-p[0],axis=1)))
    q=np.vstack((shorten(p[:i+1],eps)[:-1],shorten(np.vstack((p[i:],p[0])),eps)[:-1]))
    return q if len(q)>=3 else p

def outer_ring(r):
    # ROI is a single *outer* polygon, incorporating cavities. Preserve all original hand contours.
    labels,n=ndi.label(r)
    require(n>0,"В промежутке получился пустой срез. Добавьте опорный контур.")
    part=labels==(1+int(np.argmax(np.bincount(labels.ravel())[1:])))
    q=ndi.binary_fill_holes(part)
    p=rings(q)[0]
    simple=simplify(p)
    if np.array_equal(raster(simple,r.shape),q):p=simple
    return p,count(r^q)

def fill_roi(state):
    STEPS=last_plane(state)
    Z=levels_mm(state)
    notes={}
    levels=sorted(i for i in state["roi"] if i not in state['autoR'])
    require(len(levels)>1,'Нарисуйте контуры хотя бы на двух срезах.')
    require(0 in levels and STEPS in levels,'Начните с двух крайних срезов ROI.')
    draft={i:state['roi'][i] for i in levels}
    q=np.vstack(list(draft.values()))
    pitch=.1
    origin=q.min(0)-.5
    shape=tuple(np.ceil((q.max(0)-origin+.5)/pitch).astype(int)[::-1])
    require(max(shape)<1200,'Проверьте размер контура ROI.')
    for start,end in zip(levels,levels[1:]):
        if end-start<2:continue
        a,b=[raster((draft[i]-origin)/pitch,shape) for i in (start,end)]
        crop,out=interpolate_pair(a,b,end-start)
        for k,r in enumerate(out,start+1):
            loop,adjust=outer_ring(r)
            if adjust:notes[str(k)]=adjust
            offset=np.array([crop[1].start,crop[0].start])
            poly=(loop+offset)*pitch+origin
            check_polygon(poly,f'ROI {Z[k]:+g} мм')
            draft[k]=poly
    state['islands']=notes
    state['roi']=draft
    state['autoR']=sorted(set(draft)-set(levels))
    return len(state['autoR'])


def empty_state():
    return dict(lines={k:[] for k in EN},normal=None,roi={},autoR=[],islands={},roi_mode='fracture',half_mm=DEFAULT_HALF_MM,
                metalOff=np.array([],np.int32),metalOn=np.array([],np.int32),
                raw={k:np.array([],np.int32) for k in CAL_RAW},manual={k:[] for k in CAL_RAW},auto={k:[] for k in CAL_RAW},
                orientation=None,editedROI=False)

def dumpable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def pack(s):
    out=json.dumps(s,ensure_ascii=True,allow_nan=False,default=dumpable,separators=(',',':'))
    return base64.b64encode(zlib.compress(out.encode(),3)).decode()
def unpack(t):
    s=json.loads(zlib.decompress(base64.b64decode(t)))
    s["roi"]={int(i):np.asarray(q,float) for i,q in s["roi"].items()}
    for bank in s.get('otherContours',{}).values():
        bank['roi']={int(i):np.asarray(q,float) for i,q in bank['roi'].items()}
    for bank in [s.get('erased',{}),*s.get('generated',{}).values()]:
        for k in bank:bank[k]=np.asarray(bank[k],np.int32)
    for k in ['metalOff','metalOn']:s[k]=np.asarray(s[k],np.int32)
    for k in CAL_RAW:s['raw'][k]=np.asarray(s['raw'][k],np.int32)
    return s

def readpoints(node):
    rows=[]
    for j in range(node.GetNumberOfControlPoints()):
        if node.GetNthControlPointPositionStatus(j)!=slicer.vtkMRMLMarkupsNode.PositionDefined:continue
        pos=[0.,0.,0.]
        node.GetNthControlPointPositionWorld(j,pos)
        rows.append(pos)
    return rows

def setpoints(node,rows):
    state=node.StartModify()
    try:
        while node.GetNumberOfControlPoints()>len(rows):node.RemoveNthControlPoint(node.GetNumberOfControlPoints()-1)
        for i,row in enumerate(rows):
            if i>=node.GetNumberOfControlPoints():
                node.AddControlPointWorld(vtk.vtkVector3d(*map(float,row)))
            else:node.SetNthControlPointPositionWorld(i,*map(float,row))
    finally:node.EndModify(state)
    require(close_points(readpoints(node),rows),"Не удалось изменить точки. Проверьте блокировку линии.")
def close_points(a,b):
    return len(a)==len(b) and np.allclose(a,b,rtol=0,atol=1.e-6)

def line_node(vol,animal,key):
    n=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLMarkupsLineNode',f"RCT20 {animal} | {EN[key]}")
    tag(n,vol,animal,key)
    n.CreateDefaultDisplayNodes()
    d=n.GetDisplayNode()
    d.SetPointLabelsVisibility(False)
    d.SetPropertiesLabelVisibility(False)
    if hasattr(d,'SnapModeUnconstrained'):d.SetSnapMode(d.SnapModeUnconstrained)
    d.SetGlyphScale(1.7)
    return n

def tag(n,vol,animal,role):
    n.SetAttribute(PREFIX+'ID',animal)
    n.SetAttribute(PREFIX+'role',role)
    n.SetNodeReferenceID(PREFIX+'CT',vol.GetID())

def load_previous(nodes,vol,A,a):
    s=empty_state()
    for k in LINE_NAMES:
        if k in nodes:s['lines'][k]=readpoints(nodes[k])
    levels={4*i:np.asarray(readpoints(nodes[f'c{i}'])) for i in range(5) if f'c{i}' in nodes and len(readpoints(nodes[f'c{i}']))>=3}
    if levels:
        s.update(roi_mode='axis',half_mm=2.)
        Z=levels_mm(s)
        c,B=axes(s)
        if len(levels)>1 and ((levels[max(levels)].mean(0)-levels[min(levels)].mean(0))@B[:,2])<0:
            s['normal']=(-B[:,2]).tolist()
            c,B=axes(s)
        s['normal']=B[:,2].tolist()
        max_dev=max(np.max(abs((p-c)@B[:,2]-Z[i])) for i,p in levels.items())
        require(max_dev<=.100001,"Старая ось расходится с контурами. Для R31 откройте восстановленную копию. Исходные контуры оставлены без изменений.")
        s['roi']={i:(p-c)@B[:,:2] for i,p in levels.items()}
    if 'metal' in nodes:
        n=nodes['metal']
        met=read_mask(n,sid_for(n,'Metal'),vol)
        s.update(metalOff=nonempty((a>=UPPER)&~met),metalOn=nonempty((a<UPPER)&met))
    if 'callusInput' in nodes:
        n=nodes['callusInput']
        if n.GetAttribute('RabbitCT.calCT'):
            require(digest(a)==n.GetAttribute('RabbitCT.calCT'),"Разметка относится к другому тому КТ.")
        for k in CAL_RAW:s['raw'][k]=nonempty(read_mask(n,sid_for(n,k),vol))
    return s

def mask_editor_state(state,shape,dim,k,target,img,roi,key):
    # Only commit the current plane inside the external ROI, preserving all other labels and voxels.
    cut=plane(roi,dim,k)
    if key=='Metal':
        for name,value in [('metalOn',True),('metalOff',False)]:
            out=expand(state[name],shape)
            view=plane(out,dim,k)
            seed=plane(img,dim,k)>=UPPER
            view[cut]=((target==value)&(seed!=value))[cut]
            state[name]=nonempty(out)
    else:
        mask=expand(state['raw'][key],shape)
        plane(mask,dim,k)[cut]=target[cut]
        old=state['raw'][key]
        new=nonempty(mask)
        mark_changes(state,key,np.setdiff1d(new,old),np.setdiff1d(old,new))
        state['raw'][key]=new
        state['manual'][key]=sorted(set(state['manual'][key])|{k})
        state['auto'][key]=sorted(set(state['auto'][key])-{k})

def merge_handles(before,paths,updated,index):
    """Edit a single connected shell or a hole, not all overlapping polygons by parity.
    Old holes remain real holes. Other painted components can never be toggled off
    by an expanding contour. The result is a single boolean plane.
    """
    poly=np.asarray(updated[index])
    check_polygon(poly,"Контур")
    old=raster(paths[index],before.shape)
    new=raster(poly,before.shape)
    if np.array_equal(old,new):return before.copy()
    require(old.any(),"Нет вокселей для переноса точки.")
    # First span in the original loop borders its parent (or exterior).
    y,x=np.unravel_index(int(np.argmax(old)),old.shape)
    if before[y,x]:
        # Remove only this old exterior component, restoring any islands and holes.
        cc,_=ndi.label(before)
        piece=(cc==cc[y,x])&old
        return (before&~piece) | (new&~(old&~before))
    # The moved ring was a void. Clip it to its original shell, including neither
    # exterior pixels nor islands. Erasing is never inferred from two outer rings.
    parent=None
    for p in paths:
        shell=raster(p,before.shape)
        if not shell[y,x] or count(shell)<=count(old):continue
        if not before.ravel()[int(np.argmax(shell))]:continue
        if parent is None or count(shell)<count(parent):parent=shell
    require(parent is not None,"Для этой полости используйте ластик или кисть.")
    cc,_=ndi.label(before)
    yy,xx=np.unravel_index(int(np.argmax(parent)),parent.shape)
    enclosing=cc==cc[yy,xx]
    holes,_=ndi.label(~before)
    void=(holes==holes[y,x])&old
    return (before|void)&~(new&parent&(void|enclosing))

def mark_changes(s,key,plus,minus):
    """Record actual native edits. Cross-plane interpolation respects the eraser."""
    erase=s.setdefault('erased',{})
    e=np.union1d(erase.get(key,[]),minus)
    erase[key]=np.setdiff1d(e,plus).astype(np.int32)
    for bank in s.get('generated',{}).values():
        if key in bank:bank[key]=np.setdiff1d(bank[key],np.union1d(plus,minus)).astype(np.int32)

def interpolate_layer(state,base,dim,ids,key):
    # A thin trace from the other view is not a full anchor for this view.
    used=expand(state['raw'][key],base.shape)
    tracking=state.setdefault('generated',{}).setdefault(str(dim),{})
    own=expand(np.asarray(tracking.get(key,[]),np.int32),base.shape)
    erased=expand(np.asarray(state.get('erased',{}).get(key,[]),np.int32),base.shape)
    # A voxel can be supported by more than one direction. Track all contributors,
    # even where a second interpolation added no new visible pixels.
    shared=np.zeros_like(base,bool)
    for d,bank in state['generated'].items():
        if d!=str(dim):shared.ravel()[np.asarray(bank.get(key,[]),np.int32)]=True
    m,r,owned,blocked,others=(np.moveaxis(a,2-dim,0) for a in (used,base,own,erased,shared))
    auto=set(state['auto'][key])
    locked=set(state['manual'][key])
    anchors=sorted(set(ids)&locked)
    foreign=any(g['manual'][key] or g['auto'][key] for g in state.get('books',{}).values())
    if not foreign and len(anchors)<2:
        anchors=sorted(i for i in ids if i in locked or (i not in auto and (m[i]&r[i]).any()))
    require(len(anchors)>=2,"Обведите этот слой хотя бы на двух срезах в активной плоскости.")
    applied=[]
    for x,y in zip(anchors,anchors[1:]):
        if y-x<2:continue
        a,b=m[x]&r[x],m[y]&r[y]
        if not (a.any() and b.any()):continue
        crop,layers=interpolate_pair(a,b,y-x)
        for i,arr in enumerate(layers,x+1):
            if i not in ids or i in locked:continue
            # Recompute only voxels created by the previous fill in this direction.
            # An imported or perpendicular mask is never erased by a fill.
            if i in auto:
                m[i][owned[i]&r[i]&~others[i]]=False
                owned[i][r[i]]=False
            additions=arr&r[i][crop]&~blocked[i][crop]&(~m[i][crop]|others[i][crop])
            m[i][crop]|=additions
            owned[i][crop]|=additions
            applied.append(i)
    require(applied,"Нет промежутков для заполнения. Выберите более удалённые опорные срезы.")
    tracking[key]=nonempty(own)
    state['auto'][key]=sorted(auto|set(applied))
    state['raw'][key]=nonempty(used)
    return len(applied)

def local_labels(s,shape,box):
    return {k:expand(s['raw'][k],shape)[box].copy() for k in CAL_RAW}


def review_target(mask, box, dim, ids, after=None):
    """Return a real labelled voxel in native IJK, on the fullest or next nonempty slice.
    'mask' is cropped to 'box'. Respect the slab's signed order even for flipped scans.
    """
    j=2-dim
    native=np.moveaxis(mask,j,0)
    counts=np.count_nonzero(native,axis=(1,2))
    hits=[k for k in ids if counts[k-box[j].start]]
    if not hits:return None
    if after is None:
        k=max(hits,key=lambda n:counts[n-box[j].start])
    else:
        start=ids.index(after)+1 if after in ids else 0
        k=next(n for n in ids[start:]+ids[:start] if counts[n-box[j].start])
    points=np.argwhere(native[k-box[j].start])
    near=points[np.argmin(np.sum((points-points.mean(axis=0))**2,axis=1))]
    ijk=(np.insert(near,j,k-box[j].start)+[x.start for x in box])[::-1].copy()
    return k,ijk,len(points),len(hits)


def report(state,data,A,info):
    box,parts,m=measure(state,data,A,info)
    layers=local_labels(state,data.shape,box)
    tv=parts['TV']
    ca,cm=callus_measure(data[box],tv,parts['BV'],layers,m['voxel_mm3'])
    parts.update(ca)
    dim=native_plan(A,info[2],view_basis(state),tv)['dimension']
    axes_off=tuple(i for i in range(3) if i!=2-dim)
    cm['slices_TV']=count(tv.any(axis=axes_off))
    cm['slices_CallusBV']=count(parts['CallusBV'].any(axis=axes_off))
    return box,parts,m,cm

def num(x,prec=2):
    if x is None:return '—'
    return ('{:.'+str(prec)+'f}').format(x).replace('.',',')

def encode_rgb(img):
    def group(tag,data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    h,w=img.shape[:2]
    b=b'\x89PNG\r\n\x1a\n'+group(b'IHDR',struct.pack('>2I5B',w,h,8,2,0,0,0))
    b+=group(b'IDAT',zlib.compress(b''.join(b'\0'+row.tobytes() for row in img),5))
    return 'data:image/png;base64,'+base64.b64encode(b+group(b'IEND',b'')).decode('ascii')

def review_data(state,data,A,result,plan):
    box,P,m,cm=result
    D=plan['dimension']
    cut=2-D
    origin=np.array([i.start for i in box])
    raw=local_labels(state,data.shape,box)
    tr=raw['Cortex']&raw['CallusROI']&P['BV']
    masks={'tv':P['TV'],'bone':P['BV'],'cortex':P['Cortex'],'unknown':P['UncertainBV'],
           'new':P['CallusBV'] if 'CallusBV' in P else np.zeros_like(P['BV']),
           'high':P['BV']&(data[box]>=UPPER),'undef':P['AutoCallusBV'],'overlap':tr,'roi':P['ROI'],'screws':P['Guard'],'metal':P['Metal']}
    # CT is interpolated for viewing only. Every coloured cell is a nearest neighbour voxel.
    # Display convention and numbering match the dual native views.
    normal=A[:3,:3]/np.linalg.norm(A[:3,:3],axis=0)
    perm=max(itertools.permutations(range(3)),key=lambda p:sum(abs(normal[i,d]) for i,d in enumerate(p)))
    face=perm.index(D)
    xy=[(1,2,-1,-1),(0,2,-1,-1),(0,1,-1,-1)][face]
    u,v=xy[:2]
    right=normal[:,perm[u]]*(1 if normal[u,perm[u]]<0 else -1)
    down=normal[:,perm[v]]*(1 if normal[v,perm[v]]<0 else -1)
    inv=np.linalg.inv(A)
    mid=world(axes(state)[0],inv)
    extent=(np.argwhere(P['ROI'])+origin)[:,::-1]-mid
    length=max(8.,float(np.max(np.abs(extent[:,[perm[u],perm[v]]]*np.linalg.norm(A[:3,:3],axis=0)[[perm[u],perm[v]]])))+1.1)
    r=np.linspace(-length,length,248)
    delta=(inv[:3,:3]@right)[:,None,None]*r[None,None,:]+(inv[:3,:3]@down)[:,None,None]*r[None,:,None]
    records=[]
    for j,item in enumerate(plan['slices']):
        k=item['index']
        here=k-origin[cut]
        stats={key:count(plane(mask,D,here)) for key,mask in masks.items()}
        mid[D]=k
        g=(mid[:,None,None]+delta)[::-1]
        q=np.clip(ndi.map_coordinates(data,g,order=1,output=np.float32,cval=0.)*(255/2500),0,255).astype('u1')
        base=np.repeat(q[:,:,None],3,axis=2)
        rgb=base.copy()
        local=g-origin[:,None,None]
        for key,color,opacity in [('screws',(255,105,159),.36),('metal',(252,48,52),.8),('new',(255,136,37),.78),
                                  ('cortex',(55,141,255),.81),('unknown',(209,78,255),.82),
                                  ('undef',(255,221,31),.89),('roi',(33,229,167),1.),('high',(255,250,250),1.)]:
            ix=ndi.map_coordinates(masks[key],local,order=0,cval=0)
            if key=='roi':ix=ix&~ndi.binary_erosion(ix)
            rgb[ix]=rgb[ix]*(1-opacity)+np.array(color)*opacity
        records.append(dict(no=j+1,ct=k+1,**stats,photo=encode_rgb(base),overlay=encode_rgb(rgb)))
    return records

def make_report(path,animal,state,data,A,result,plan,ident,rows,source=VER,verified=False):
    """Self-contained local report. No network requests or external viewers required."""
    box,p,m,cm=result
    info=review_data(state,data,A,result,plan)
    peak=max(info,key=lambda s:(s['undef'],s['high'],s['bone']))
    priority=sorted([x for x in info if x['undef']],key=lambda r:-r['undef'])[:3] or [peak]
    n=len(info)
    nb=m['BV_n']
    nt=m['TV_n']
    vv=m['voxel_mm3']
    can=cm['state']=='MEASURED'
    def pct(a,b):
        return num(100*a/b)+' %' if b and a is not None else '—'
    def vol(k):
        return num(k*vv,3) if k is not None else '—'
    def esc(x):return html.escape(str(x),quote=True)
    ct=esc(animal)
    runs=[r for r in rows if r.get('animal')==animal and r.get('version')==METHOD]
    same=all(all(str(r.get(k))==str(runs[-1].get(k)) for k in ['BV_mm3','TV_mm3','CallusBV_mm3','CortexMarkedBV_mm3']) for r in runs)
    note=(f'В сводке {len(runs)} сохранения для {ct}. '+('Объёмы TV, BV, мозоли и кортикала совпадают. ' if same else 'В таблице ниже использован выбранный расчёт. ')+
          'Единица анализа — одно животное.') if len(runs)>1 else 'Единица анализа — одно животное.'
    flags=' '.join(m['flags']+cm['flags'])
    legend=[('Расчётная мозоль',cm['CallusBV_n'],'#fa8a2c'),('Кортикал',cm['CortexMarkedBV_n'],'#3c87e1'),
            ('Неясно (вручную)',cm['UncertainBV_n'],'#bc54db')]
    breakdown=''.join(f'<tr><td><i style="background:{col}"></i>{label}</td><td>{v if v is not None else "—"}</td><td>{vol(v)}</td><td>{pct(v,nb)}</td><td>{pct(v,nt)}</td></tr>' for label,v,col in legend)
    segments=''.join(f'<span style="width:{100*k/nb}%;background:{col}"></span>' for label,k,col in legend if k and nb)
    warning='' if can else '<p class="note">В BV нет вокселей при заданном пороге.</p>'
    overlayLegend=legend+[('Из мозоли автоматически',cm['AutoCallusBV_n'],'#efc332')]
    targets=' &nbsp;·&nbsp; '.join(f'<a href="#review" onclick="pick({r["no"]-1})">ROI {r["no"]} / КТ {r["ct"]}</a> ({r["undef"]})' for r in priority)
    maprows=''
    for r in info:
        k=r['no']
        pctbar=r['undef']*100/max(1,peak['undef'])
        maprows+=f"""<tr id="row{k}" onclick="pick({k-1})"><td><a href="#review">{k} / {n}</a></td><td>{r['ct']}</td><td>{r['tv']}</td>
        <td>{r['bone']}</td><td>{r['new'] if can else '—'}</td><td>{r['cortex']}</td><td>{r['unknown']}</td><td class="meter" style="--pct:{pctbar}%">{r['undef']}</td><td>{r['overlap']}</td></tr>"""
    pics=''.join(f"""<div class="tile"><b>ROI {r['no']} &nbsp;·&nbsp; КТ {r['ct']}</b><img alt="Маски на поперечном срезе {r['ct']}" src="{r['overlay']}">
      Автоматически {r['undef']} из {r['bone']}<br>{pct(r['undef'],r['bone'])} BV среза</div>""" for r in priority)
    check="Результат рассчитан по текущим маскам. Источники разметки сохранены отдельно."
    highLinks=', '.join(f'<a href="#review" onclick="pick({r["no"]-1})">{r["ct"]}</a> ({r["high"]})' for r in info if r['high'])
    highNote=('<p class="note">Белым отмечены воксели ≥3000 в BV. Срезы КТ и число таких вокселей — '+highLinks+'. Сравните с исходной КТ.</p>') if highLinks else ''
    vals=' &nbsp;·&nbsp; '.join(str(t)+' → '+num(m['pct_'+str(t)])+' %' for t in (900,1000,1100))
    buf="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rabbit CT · """+ct+"""</title><style>
*{box-sizing:border-box} :root{font:16px/1.46 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;color:#142e40;background:#eef2f5}
body{margin:0}main{max-width:1000px;margin:20px auto}section{background:white;padding:36px 44px;margin-bottom:18px;border-radius:12px}
h1,h2,h3,p,figure{margin:0}h1{font-size:32px;line-height:1.15;letter-spacing:-.7px}h2{margin-top:24px;font-size:21px}p{margin-top:10px}
header{display:flex;justify-content:space-between;align-items:center;color:#0c7468;text-transform:uppercase;letter-spacing:1.4px;font-size:12px;font-weight:700;
padding-bottom:10px;border-bottom:1px solid #d5e0e6;margin-bottom:18px}.tiny,footer,small{font-size:14px;color:#496374}footer{margin-top:22px;border-top:1px solid #dce5eb;padding-top:10px}
.metrics,.mini,.pair{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:20px 0 12px}.metrics div{background:#f1f5f7;border-radius:8px;padding:17px}
.metrics b{font-size:30px;letter-spacing:-.55px;display:block;margin:6px 0 2px;white-space:nowrap}.metrics div:first-child{color:white;background:#096c62}
.metrics div:first-child small{color:#ddf6f1}.band{height:15px;display:flex;margin:14px 0 10px;overflow:hidden;border-radius:4px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:15px}
td,th{border-bottom:1px solid #dee6ec;padding:9px 8px;text-align:right}td:first-child,th:first-child{text-align:left}
th{font-size:13px;font-weight:600;color:#486275}tfoot{font-weight:bold;background:#edf5f5}i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:8px}
a{color:#026c65;text-underline-offset:3px;font-weight:bold}.note{padding:14px 16px;background:#fff7d9;border-left:4px solid #e6bf32;margin:14px 0;border-radius:3px}
#review{scroll-margin:10px}.pair{grid-template-columns:repeat(2,minmax(0,1fr))}figure, .tile{font-size:14px;color:#344e62}
img{display:block;width:100%;border-radius:7px;margin:7px 0}.pair img{background:#101112}.pair figure,.tile{min-width:0}
.controls{display:flex;align-items:center;gap:12px;margin:18px 0}button{border:none;background:#096c62;color:white;padding:10px 15px;border-radius:6px;font-size:15px;cursor:pointer}
input{flex:1;accent-color:#096c62}.selected{background:#e8f4f3}#list tr:hover{background:#f0f7f7;cursor:pointer}
.meter{background:linear-gradient(to right,#ffe797 var(--pct),transparent var(--pct));font-weight:600}
#list td{padding:7px 10px}#list th{line-height:1.22}.wide{overflow:auto}.printonly{display:none}.hairline{border-top:1px solid #d7e3e7;padding-top:12px}
@media(max-width:720px){section{padding:20px 15px}main{margin:0}.metrics,.pair{grid-template-columns:1fr}td,th{font-size:13px;padding:7px}h1{font-size:25px}.controls{gap:4px}.controls input{min-width:40px}}
@page{size:A4;margin:13mm 14mm}
@media print{*{print-color-adjust:exact;-webkit-print-color-adjust:exact}body,:root{background:white;font-size:10pt}main{margin:0}section{padding:0;margin:0;break-before:page;border:0}section:first-child{break-before:avoid}
h1{font-size:21pt}h2{font-size:14pt;margin-top:12pt}.tiny,footer,small,.tile{font-size:9pt}
.metrics b{font-size:19pt}.metrics div{padding:10pt}.metrics{margin:12pt 0 6pt}
table{font-size:10pt}th{font-size:9pt}#list td,td{padding:5px 6px}tr{break-inside:avoid}
.wide{overflow:visible}.screen{display:none}.printonly{display:block}.pair{margin-top:7pt}.pair img{max-height:73mm;object-fit:contain}
a{text-decoration:none}footer{margin-top:12pt}.mini{margin:12pt 0}}
</style><main>"""
    buf+=f"""<section><header><span>Rabbit CT &nbsp; / &nbsp; {esc(source)} &nbsp; · &nbsp; {ct}</span><span>{METHOD} &nbsp; / &nbsp; 01</span></header>
<h1>Сколько кости в области перелома</h1>
<p class="tiny">ROI <b>{slab_name(state)}</b> &nbsp;·&nbsp; Ширина {mmstr(2*half_width(state))} мм<br>Расчёт {esc(ident)} &nbsp;·&nbsp; КТ {data.shape[2]} × {data.shape[1]} × {data.shape[0]} &nbsp;·&nbsp; один воксель {num(vv,5)} мм³</p>
<div class="metrics"><div>Доля кости в TV<b>{num(m['BVTV_pct'])} %</b><small>BV / TV после исключений</small></div>
<div>Кость · BV<b>{num(m['BV_mm3'])} мм³</b><small>Порог ≥ {MAIN} в шкале КТ</small></div>
<div>Объём анализа · TV<b>{num(m['TV_mm3'])} мм³</b><small>После исключений</small></div></div>
<h2>Из чего состоит BV</h2><p class="tiny">В столбце «от BV» знаменатель — вся выделенная кость. В столбце «от TV» — весь объём анализа, включая участки ниже порога.</p>
<div class="band">{segments}</div>
<div class="wide"><table><thead><tr><th>Категория в BV</th><th>Воксели</th><th>мм³</th><th>от BV</th><th>от TV</th></tr></thead><tbody>{breakdown}</tbody>
<tfoot><tr><td>Вся кость</td><td>{nb}</td><td>{vol(nb)}</td><td>{pct(nb,nb)}</td><td>{pct(nb,nt)}</td></tr></tfoot></table></div>{warning}
<p class="note"><b>Расчётная мозоль {vol(cm['CallusBV_n'])} мм³</b>, из них по контуру {vol(cm['ManualCallusBV_n'])} мм³, автоматически {vol(cm['AutoCallusBV_n'])} мм³. Обе части уже включены в итог. {'Больше всего автоматически добавлено на срезах '+targets+'.' if cm['AutoCallusBV_n'] else ''}</p>
<p>Из BV вычитаются кортикал и явно отмеченные неясные участки. Пока кортикал размечен частично, его пропущенные участки увеличивают оценку мозоли. Уточнение класса внутри BV сохраняет BV/TV.</p>
<h2>Как получен объём анализа</h2>
<p>Из исходной ROI объёмом <b>{vol(m['outer_n'])} мм³</b> исключено <b>{vol(m['excluded_vox'])} мм³</b> ({num(m['excluded_pct'])} %).
На сам металл приходится {vol(m['removed_metal_n'])} мм³, на дополнительную границу 0,3 мм — {vol(m['removed_margin_only_n'])} мм³, на оставшуюся часть отступа винтов — {vol(m['removed_screws_extra_n'])} мм³. Совпадающие области вычтены один раз.</p>
<p class="tiny">После исключений осталось {nt} вокселей. Из них {nt-nb} ниже порога кости. Они входят только в TV. Из них {cm['Cortex_below_threshold_n']} вокс. попало в контур кортикала, {cm['ManualCallus_below_threshold_n']} — в оставшийся контур мозоли. В BV после правки металла осталось {m['restored_to_BV_n']} вокс. ≥{UPPER}.</p>
<h2>Согласованность с порогом ≥{MAIN}</h2><p>Доля вокселей, прошедших порог внутри TV, для контура кортикала составляет {pct(cm['CortexMarkedBV_n'],cm['CortexTV_n'])}, для контура мозоли после вычитания кортикала и неясных участков — {pct(cm['ManualCallusBV_n'],cm['ManualCallusTV_n'])}. Прочерк означает отсутствие соответствующего контура в TV. Порог выделяет минерализованные участки и сам по себе не определяет их происхождение.</p>"""
    buf+=f"""<footer>{note} Результат исследовательский. Классы отражают разметку и порог КТ. По нему нельзя установить возраст ткани.</footer></section>
<section id="review"><header><span>{ct} &nbsp; / &nbsp; Карта разметки</span><span>02</span></header>
<h1>Где уточнить ткань</h1><p class="tiny">Слева исходный срез, справа те же координаты с масками. Показаны участки BV после исключений. Зелёная граница ограничивает ROI, розовым отмечен отступ винтов, красным — металл.</p>
{highNote}<div class="controls screen"><button id="prev" aria-label="Предыдущий срез">‹</button><input id="pos" type="range" min="0" max="{n-1}" value="{peak['no']-1}" aria-label="Срез ROI"><button id="next" aria-label="Следующий срез">›</button><button id="peak">{'Где больше авто' if peak['undef'] else 'К контрольному срезу'}</button></div>
<h2 id="slice">ROI {peak['no']} / {n} · КТ {peak['ct']}</h2><div class="pair"><figure>Исходная КТ<img alt="Срез КТ" id="photo" src="{peak['photo']}"></figure>
<figure>КТ с масками<img alt="Разметка поверх КТ" id="overlay" src="{peak['overlay']}"></figure></div>
<p class="tiny">{' &nbsp; '.join(f'<i style="background:{col}"></i>{label}' for label,v,col in overlayLegend)}</p>
<p id="sliceStats" class="note">Автоматически {peak['undef']} из {peak['bone']} вокселей BV.</p>
<h2>{'Срезы с наибольшей автодобавкой' if cm['AutoCallusBV_n'] else 'Контрольный срез'}</h2><div class="mini">{pics}</div>
<p class="tiny">При уточнении границы сравните отмеченные участки с соседними срезами вдоль кости. Если происхождение участка неясно, отметьте его как «Неясно», чтобы исключить из расчётной мозоли. Жёлтая часть уже входит в мозоль.</p>
<footer>{check} Проверка файлов не определяет анатомическую правильность ручной разметки.</footer></section>"""
    buf+=f"""<section><header><span>{ct} &nbsp; / &nbsp; Разбор по срезам</span><span>03</span></header>
<h1>Распределение по срезам</h1>
<p class="tiny">Все значения в таблице даны в вокселях. ROI — порядковый номер поперечного среза в зоне анализа. КТ — номер на шкале Rabbit CT 2.2, начиная с 1. <span class="screen">Нажмите на номер ROI для просмотра снимка.</span></p>
<div class="wide"><table id="list"><thead><tr><th>ROI</th><th>КТ</th><th>TV</th><th>BV</th><th>Мозоль<br>в BV</th><th>Кортикал<br>в BV</th><th>Неясно</th><th>Из мозоли<br>авто</th><th>Нало-<br>жение*</th></tr></thead>
<tbody>{maprows}</tbody><tfoot><tr><td>Всего</td><td></td><td>{nt}</td><td>{nb}</td><td>{cm['CallusBV_n'] if can else '—'}</td><td>{cm['CortexMarkedBV_n']}</td><td>{cm['UncertainBV_n']}</td><td>{cm['AutoCallusBV_n']}</td><td>{cm['TwinBV_n']}</td></tr></tfoot></table></div>
<p class="tiny">* В {cm['CallusROI_Cortex_overlap_in_TV_n']} вокс. TV пересекаются ручные контуры мозоли и кортикала. Из них {cm['TwinBV_n']} в BV ({vol(cm['TwinBV_n'])} мм³). При перекрытии «Неясно» имеет приоритет, затем кортикал. Столбец наложения справочный, второй раз к BV его не прибавляют.</p>
<h2>Правила расчёта</h2><p>ROI {slab_name(state)}. Ширина {mmstr(2*half_width(state))} мм. {'Отступ измерен по нормали к плоскости, проходящей через линию перелома.' if orient_mode(state)=='fracture' else 'Отступ вдоль оси кости от середины линии перелома.'} Для каждого винта учтён отступ 2 мм, включая область за концом. На пластину этот отступ не распространяется. Исходный порог металла ≥ {UPPER} с учётом ручной коррекции.</p>
<p><b>Доля BV/TV при разных порогах</b><br>{vals}</p><p class="tiny">Основной порог {MAIN} в исходной шкале КТ. Два других значения показывают чувствительность результата к выбору порога. {esc(flags)}</p>
<footer>Итог получают делением суммы вокселей BV на сумму вокселей TV. Доля от среза к срезу может различаться. Не усредняйте проценты отдельных срезов.</footer></section>
</main><script>const rows={json.dumps(info,default=dumpable,separators=(',',':'))},best={peak['no']-1};"""
    buf+="""
const byId=id=>document.getElementById(id);
function pick(q){
 let i=Math.max(0,Math.min(rows.length-1,Number(q))),r=rows[i];
 byId('pos').value=i;
 for(const k of ['photo','overlay'])byId(k).src=r[k];
 byId('slice').textContent='ROI '+r.no+' / '+rows.length+'   ·   КТ '+r.ct;
 byId('sliceStats').textContent='В мозоли автоматически '+r.undef+' из '+r.bone+' вокселей BV'+(r.bone?' ('+(100*r.undef/r.bone).toFixed(2).replace('.',',')+' %).':'.')+' Наложение кортикала и мозоли в BV — '+r.overlap+' вокс.';
 document.querySelectorAll('#list tbody tr').forEach((el,j)=>el.classList.toggle('selected',j===i));
}
byId('pos').oninput=e=>pick(e.target.value);
byId('prev').onclick=()=>pick(Number(byId('pos').value)-1);
byId('next').onclick=()=>pick(Number(byId('pos').value)+1);
byId('peak').onclick=()=>pick(best);
pick(best);
</script></html>"""
    path.write_text(buf,encoding='utf-8')

STYLE="""
QWidget#rct20 { background:#f6f8fb; }
QLabel, QCheckBox { color:#263e50; font-size:13px; }
QLabel#title { font-size:18px; font-weight:600; color:#10344a; }
QLabel#small { font-size:12px; color:#486172; }
QLabel#big { font-size:28px; font-weight:700; color:#086b61; }
QPushButton, QComboBox, QLineEdit, QDoubleSpinBox { background:white; color:#143249;
    font-size:13px; border:1px solid #c3d1db; border-radius:6px; padding:7px 8px; }
QPushButton:hover { background:#e2eeef; border-color:#579c96; }
QPushButton:checked { background:#d2f3ec; border-color:#228d82; color:#00564c; font-weight:600; }
QPushButton#primary, QPushButton#tab:checked {background:#0b6863;color:white;border-color:#0b6863;font-weight:600;}
QPushButton#primary:hover {background:#095951;}
QPushButton#missing {background:#fff4c2; color:#644700; border-color:#dfbc49; font-weight:600; padding:6px 5px;}
QPushButton#missing:hover {background:#ffe27c; border-color:#c99514;}
QPushButton#missing:disabled {background:#f4f4ed; border-color:#dbe0de; color:#7a827f;}
QPushButton#uncertain {background:#f8edff; color:#62387b; border-color:#d3b9e8; padding:4px;}
QPushButton#uncertain:hover {background:#eed4ff;}
QPushButton:disabled {background:#edf1f4;color:#83939e; border-color:#dbe3eb;}
QPushButton#board {background:#060a0e;border:none;padding:0;border-radius:0;}
QComboBox QAbstractItemView {background:white;color:#133148;selection-background-color:#106961;selection-color:white;}
QSlider::groove:horizontal {background:#d4dfe8;height:6px;border-radius:3px;}
QSlider::handle:horizontal {background:#0b6863;border-radius:7px;width:14px;margin:-4px 0;}
QToolTip {color:#143249; background:#fff;}
QWidget#toolbar22 QPushButton, QWidget#toolbar22 QComboBox, QWidget#toolbar22 QDoubleSpinBox {padding:4px 7px;font-size:13px;}
QWidget#toolbar22 QPushButton#primary, QWidget#toolbar22 QPushButton#tab:checked {background:#0b6863;color:white;}
QWidget#toolbar22 QLabel#title {font-size:14px;}
QWidget#toolbar22 QSlider {min-width:36px;}
"""
def label(h,text,style=''):
    q=qt.QLabel(text)
    q.setTextFormat(qt.Qt.PlainText)
    q.setWordWrap(True)
    if style:q.setObjectName(style)
    h.addWidget(q)
    return q
def row(p):
    h=qt.QHBoxLayout()
    h.setSpacing(6)
    p.addLayout(h)
    return h
def show(n,yes):
    if n and n.GetScene() and n.GetDisplayNode():n.SetDisplayVisibility(bool(yes))
def page(stack):
    z=qt.QWidget()
    stack.addWidget(z)
    p=qt.QVBoxLayout(z)
    p.setContentsMargins(0,5,0,3)
    p.setSpacing(8)
    return p

class RabbitWindow:
    def __init__(self):
        self.vol=None
        self.state=None
        self.nodes={}
        self.page=-1
        self.activeLine='axis'
        self.layer='ROI'
        self.editlayer='ROI'
        self.tool='Точки'
        self.index=last_plane(empty_state())//2
        self.nativeIndex=None
        self.busy=False
        self.drag=None
        self.pending=[]
        self.pendingRedo=[]
        self.selectedHandles=[]
        self.cache={}
        self.history=[]
        self.redoStack=[]
        self.result=None
        self.outseg=None
        self.preview=None
        self.started=False
        self.ready=False
        self.pane=0
        self.compact=False
        self.large=False
        self.cross=None
        self.editor=None
        self.live=self.guides=None
        self.attached={}
        self.sig={}
        self.liveIDs={}
        self.inSync=False
        self.snapView={}
        self.fastImage={}
        self.anchorBounds=(0,last_plane(empty_state()))
        self.win=qt.QWidget(slicer.util.mainWindow(),qt.Qt.Tool)
        self.win.setObjectName('rct20')
        self.win.setWindowTitle("Rabbit CT  2.2     •     BV/TV")
        self.win.setStyleSheet(STYLE)
        screens=slicer.app.screens()
        avail=screens[0].availableGeometry.size() if screens else qt.QSize(1200,820)
        self.side=int(max(306,min(616,(avail.width()-470)//2,avail.height()-220)))
        self.height=max(630,min(794,avail.height()-86))
        root=qt.QHBoxLayout(self.win)
        root.setContentsMargins(8,6,8,6)
        root.setSpacing(8)
        panel=self.panel=qt.QWidget()
        self.regularSide=self.side
        panel.setFixedWidth(376)
        root.addWidget(panel)
        left=qt.QVBoxLayout(panel)
        left.setContentsMargins(0,0,0,0)
        left.setSpacing(7)
        h=row(left)
        self.headRow=h
        self.head=label(h,"Rabbit CT","title")
        h.addStretch(1)
        self.collapse=self.btn(h,"В Slicer",self.fold)
        self.collapse.setToolTip("Свернуть снимки Rabbit CT и оставить панель рядом с тремя окнами Slicer")
        self.change=self.btn(h,"Сменить КТ",self.change_ct)
        self.bar=qt.QWidget()
        l=qt.QVBoxLayout(self.bar)
        l.setContentsMargins(0,0,0,0)
        l.setSpacing(10)
        left.addWidget(self.bar)
        h=row(l)
        self.saveRow=h
        self.u=self.btn(h,"↶ Отменить",lambda:self.undo(False))
        self.r=self.btn(h,"↷ Вернуть",lambda:self.undo(True))
        self.savebtn=self.btn(h,"Сохранить .mrb",self.save_copy)
        self.savebtn.setToolTip("Сохранить новую копию сцены со всеми правками")
        h=row(l)
        self.tabsRow=h
        self.tabs=[self.btn(h,t,lambda i=i:self.switch(i),'tab',True) for i,t in enumerate(('1  Линии','2  Разметка','3  Результат'))]
        self.stack=qt.QStackedWidget()
        left.addWidget(self.stack,1)
        p=page(self.stack)
        label(p,"Открыть исследование","title")
        label(p,"Выберите исходный том КТ и укажите номер животного.")
        self.volumes=qt.QComboBox()
        p.addWidget(self.volumes)
        self.volumes.connect('currentIndexChanged(int)',lambda *_: self.pick_id())
        self.code=qt.QLineEdit()
        self.code.setPlaceholderText("Номер кролика, например R31")
        p.addWidget(self.code)
        self.btn(p,"Начать или продолжить",self.attach,'primary')
        self.btn(p,"Обновить список КТ",self.scan)
        p.addStretch(1)
        p=page(self.stack)
        label(p,"Четыре линии","title")
        self.linebuttons={}
        for key,t in LINE_NAMES.items():
            b=self.btn(p,t,lambda key=key:self.choose_line(key),toggle=True)
            self.linebuttons[key]=b
        self.tip=label(p,"","small")
        self.tip.setMinimumHeight(44)
        h=row(p)
        self.restart=self.btn(h,"Задать заново",self.restart_line)
        self.btn(h,"Обычные срезы",self.reset_views)
        label(p,"Ориентация ROI и отступ в каждую сторону","small")
        h=row(p)
        self.roiMode=qt.QComboBox()
        self.roiMode.addItems([MODE_NAMES[m] for m in ROI_CHOICES])
        self.roiMode.setToolTip("Выбор плоскости относится только к границам ROI.")
        h.addWidget(self.roiMode,1)
        self.roiOffset=qt.QDoubleSpinBox()
        self.roiOffset.setDecimals(2)
        self.roiOffset.setRange(.05,100.)
        self.roiOffset.setSingleStep(.25)
        self.roiOffset.setValue(DEFAULT_HALF_MM)
        self.roiOffset.setPrefix("± ")
        self.roiOffset.setSuffix(" мм")
        self.roiOffset.setKeyboardTracking(False)
        self.roiOffset.setToolTip("Отступ ROI с каждой стороны. Отступ винтов остаётся равным 2 мм.")
        h.addWidget(self.roiOffset)
        self.slabInfo=label(p,"","small")
        self.slabInfo.setMinimumHeight(34)
        self.roiMode.connect("currentIndexChanged(int)",lambda *_:self.safe(self.set_roi_choice))
        self.roiOffset.connect("valueChanged(double)",lambda *_:self.safe(self.set_roi_choice))
        p.addStretch(1)
        self.btn(p,"К разметке  →",lambda:self.switch(1),'primary')
        p=page(self.stack)
        self.editLayout=p
        self.layers=qt.QComboBox()
        for k,t in TITLES.items():self.layers.addItem(t)
        self.layers.connect("activated(int)",lambda i:self.safe(lambda:self.choose_layer(list(TITLES)[i])))
        p.addWidget(self.layers)
        self.editHelp=label(p,"","small")
        self.editHelp.setMinimumHeight(35)
        self.loc=label(p,"")
        self.loc.setStyleSheet('font-weight:600; color:#0e544f;')
        h=row(p)
        self.btn(h,"‹",lambda:self.navigate(-1))
        self.slideRow=h
        self.slider=qt.QSlider(qt.Qt.Horizontal)
        h.addWidget(self.slider,1)
        self.slider.connect("valueChanged(int)",lambda v:self.safe(lambda:self.jump(v)))
        self.btn(h,"›",lambda:self.navigate(1))
        self.quick=qt.QWidget()
        q=qt.QHBoxLayout(self.quick)
        q.setContentsMargins(0,0,0,0)
        q.setSpacing(4)
        self.zbuttons=[self.btn(q,t,lambda i=i:self.jump(i*last_plane(self.state)//4),toggle=True) for i,t in enumerate(('−2','−1','0 мм','+1','+2'))]
        p.addWidget(self.quick)
        self.toolsBox=qt.QWidget()
        h=qt.QHBoxLayout(self.toolsBox)
        h.setContentsMargins(0,0,0,0)
        self.tools={t:self.btn(h,t,lambda t=t:self.choose_tool(t),toggle=True) for t in ('Точки','Кисть','Ластик')}
        p.addWidget(self.toolsBox)
        self.radius=qt.QDoubleSpinBox()
        self.radius.setRange(.2,5.)
        self.radius.setSingleStep(.2)
        self.radius.setDecimals(1)
        self.radius.setValue(.8)
        self.radius.setSuffix(" мм")
        self.radius.setToolTip('Диаметр кисти или ластика')
        h.addWidget(self.radius)
        h=row(p)
        self.doneRow=h
        self.done=self.btn(h,'Замкнуть',self.complete)
        self.clearSlice=self.btn(h,'Очистить срез',self.clear_slice)
        self.fillbtn=self.btn(p,"Заполнить между срезами",self.fill,'primary')
        self.done.setToolTip('Правый щелчок или нажатие на первую точку соединит концы контура')
        self.fillbtn.setToolTip("Fill between slices • только текущий слой. Ручные срезы сохраняются.")
        # The yellow provenance overlay never changes classification.
        self.reviewBox=qt.QWidget()
        panelReview=qt.QVBoxLayout(self.reviewBox)
        panelReview.setContentsMargins(0,0,0,0)
        panelReview.setSpacing(5)
        h=row(panelReview)
        self.autoRow=h
        self.showMissing=qt.QCheckBox("Подсветить авто")
        self.showMissing.setToolTip("Жёлтым выделена часть расчётной мозоли без исходного контура. Она уже включена в оранжевый объём.")
        self.showMissing.setChecked(False)
        self.showMissing.connect("clicked()",lambda:self.safe(self.toggle_missing))
        h.addWidget(self.showMissing)
        self.missingStats=label(h,"","small")
        h.setStretch(1,1)
        self.missingStats.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
        h=row(panelReview)
        self.findRow=h
        self.findMissing=self.btn(h,"Где больше авто?",self.goto_missing,'missing')
        self.findMissing.setToolTip("Перейти к поперечному срезу с наибольшим числом жёлтых вокселей.")
        self.nextMissing=self.btn(h,"Следующий ›",lambda:self.goto_missing(advance=True))
        self.nextMissing.setToolTip("Следующий поперечный срез с автоматической добавкой по кругу.")
        h.setStretch(0,2)
        h.setStretch(1,1)
        self.reviewParent=panelReview
        self.findUncertain=self.btn(panelReview,"К участкам «Неясно»  →",lambda:self.goto_missing(advance=True,manual=True),'uncertain')
        self.findUncertain.setToolTip("Найти вручную отмеченный лиловый участок и включить ластик. Сами метки остаются на месте.")
        p.addWidget(self.reviewBox)
        self.guide=label(p,"","small")
        self.guide.setMinimumHeight(32)
        p.addStretch(1)
        self.nextbtn=self.btn(p,"Дальше  →",self.next_layer)
        p=page(self.stack)
        label(p,'BV/TV после исключений','title')
        self.value=label(p,'','big')
        self.totals=label(p,'')
        self.callabel=label(p,'')
        self.callabel.setMinimumHeight(72)
        self.alerts=label(p,'','small')
        self.goMissing=self.btn(p,"Где больше авто?",self.goto_missing)
        self.goMissing.setToolTip("Поперечный срез с наибольшим числом автоматически добавленных вокселей")
        h=row(p)
        self.btn(h,"‹",lambda:self.navigate(-1))
        self.resultSlider=qt.QSlider(qt.Qt.Horizontal)
        h.addWidget(self.resultSlider,1)
        self.resultSlider.connect("valueChanged(int)",lambda v:self.safe(lambda:self.jump(v)))
        self.btn(h,"›",lambda:self.navigate(1))
        label(p,"В отчёте — объёмы, доли и карта срезов. Для правки вернитесь к разметке.","small")
        p.addStretch(1)
        self.btn(p,"Сохранить отчёт и сцену",self.export,'primary')
        self.info=label(left,"")
        self.info.setMinimumHeight(54)
        self.info.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        self.right=qt.QWidget()
        root.addWidget(self.right,0,qt.Qt.AlignVCenter)
        box=qt.QVBoxLayout(self.right)
        box.setContentsMargins(0,0,0,0)
        box.setSpacing(4)
        self.top=qt.QWidget()
        self.top.setObjectName('toolbar22')
        box.addWidget(self.top)
        views=row(box)
        views.setSpacing(10)
        self.boards=[]
        self.titles=[]
        self.pickers=[]
        self.numbers=[]
        self.scrollers=[]
        self.shortcuts=[]
        self.panels=[]
        self.solo=None
        self.paneWidgets=[]
        self.expandButtons=[]
        self.zooms=[]
        self.zoomIn=[]
        self.zoomOut=[]
        self.factors=(1.,1.5,2.,2.5,3.,4.,5.,6.,8.)
        self.drawPane=0
        for i in range(2):
            wrapper=qt.QWidget()
            self.paneWidgets.append(wrapper)
            views.addWidget(wrapper,1)
            col=qt.QVBoxLayout(wrapper)
            col.setContentsMargins(0,0,0,0)
            col.setSpacing(2)

            bar=row(col)
            self.btn(bar,"‹",lambda i=i:self.step(i,-1))
            self.titles.append(self.btn(bar,"Поперёк" if i==0 else "Вдоль",lambda i=i:self.select_pane(i),toggle=True))
            self.titles[-1].setSizePolicy(qt.QSizePolicy.Expanding,qt.QSizePolicy.Fixed)
            picks={}
            for name,title,accent,bg in (('Red','Красный','#b93328','#ffe2de'),
                                          ('Yellow','Жёлтый','#976000','#fff0ad'),
                                          ('Green','Зелёный','#19744e','#d1f6df')):
                b=self.btn(bar,title,lambda i=i,name=name:self.choose_view(i,name),toggle=True)
                b.setSizePolicy(qt.QSizePolicy.Expanding,qt.QSizePolicy.Fixed)
                b.setStyleSheet("QPushButton{padding:6px 2px;color:"+accent+
                                ";border-bottom:2px solid "+accent+";} QPushButton:checked {background:"+
                                bg+";color:"+accent+";border:2px solid "+accent+
                                ";font-weight:bold;} QPushButton:hover {background:"+bg+";}")
                b.setToolTip("Выбрать "+title.lower()+" срез Slicer. Если он уже виден, окна поменяются местами.")
                picks[name]=b
            self.pickers.append(picks)
            self.btn(bar,"›",lambda i=i:self.step(i,1))
            bar.setSpacing(3)
            down=self.btn(bar,"−",lambda i=i:self.zoom_step(i,-1))
            down.setFixedWidth(30)
            down.setToolTip("Уменьшить только этот снимок")
            self.zoomOut.append(down)
            zoom=qt.QComboBox()
            zoom.addItems([mmstr(f)+'×' for f in self.factors])
            zoom.setCurrentIndex(1)
            zoom.setFixedWidth(72)
            zoom.setToolTip("Масштаб этого окна. Shift + щелчок задаёт центр.")
            bar.addWidget(zoom)
            self.zooms.append(zoom)
            zoom.connect('currentIndexChanged(int)',lambda v,i=i:self.safe(lambda:self.zoom_changed(i)))
            up=self.btn(bar,"+",lambda i=i:self.zoom_step(i,1))
            up.setFixedWidth(30)
            up.setToolTip("Увеличить только этот снимок")
            self.zoomIn.append(up)
            big=self.btn(bar,"",lambda i=i:self.one_view(i))
            big.setFixedWidth(30)
            big.setIconSize(qt.QSize(15,15))
            big.setIcon(self.win.style().standardIcon(qt.QStyle.SP_TitleBarMaxButton))
            big.setAccessibleName("Развернуть срез")
            big.setToolTip("Развернуть этот срез на весь экран")
            self.expandButtons.append(big)
            info=label(col,"","small")
            info.setWordWrap(False)
            info.setAlignment(qt.Qt.AlignCenter)
            info.setFixedHeight(17)
            self.numbers.append(info)
            frame=qt.QScrollArea()
            frame.setFrameShape(qt.QFrame.NoFrame)
            frame.setVerticalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
            frame.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
            frame.setFixedSize(self.side,self.side)
            board=qt.QPushButton(frame.viewport())
            board.setObjectName("board")
            board.setFixedSize(self.side,self.side)
            board.setIconSize(qt.QSize(self.side,self.side))
            board.setFocusPolicy(qt.Qt.NoFocus)
            board.setMouseTracking(True)
            board.setCursor(qt.QCursor(qt.Qt.CrossCursor))
            board.connect('pressed()',lambda i=i:self.safe(lambda:self.pane_press(i)))
            board.connect('released()',lambda i=i:self.safe(lambda:self.pane_release(i)))
            board.setContextMenuPolicy(qt.Qt.CustomContextMenu)
            board.connect('customContextMenuRequested(QPoint)',lambda _,i=i:self.safe(lambda:self.finish_pane(i)))
            col.addWidget(frame,0,qt.Qt.AlignHCenter)
            self.boards.append(board)
            self.panels.append(frame)
            sc=frame.verticalScrollBar()
            sc.setRange(-30000,30000)
            sc.setValue(0)
            sc.setSingleStep(1)
            sc.setPageStep(1)
            sc.connect("valueChanged(int)",lambda n,i=i:self.wheel(i,n))
            self.scrollers.append(sc)
        self.board=self.boards[0]
        self.caption=label(box,"","small")
        self.caption.setWordWrap(False)
        self.caption.setSizePolicy(qt.QSizePolicy.Ignored,qt.QSizePolicy.Fixed)
        self.caption.setFixedHeight(17)
        self.notice=label(box,"","small")
        self.notice.setWordWrap(False)
        self.notice.setSizePolicy(qt.QSizePolicy.Ignored,qt.QSizePolicy.Fixed)
        self.notice.setFixedHeight(19)
        self.footer=qt.QWidget()
        h=self.under=qt.QHBoxLayout(self.footer)
        h.setContentsMargins(0,0,0,0)
        box.addWidget(self.footer)
        self.bigBtn=self.btn(h,'Крупно',self.toggle_large,'primary')
        self.bigBtn.setToolTip("F11 открывает редактор на весь экран. Рисуйте в обоих окнах. Shift + щелчок совмещает срезы. Esc возвращает прежний размер.")
        self.esc=qt.QShortcut(qt.QKeySequence('Esc'),self.win)
        self.esc.setEnabled(False)
        self.fullKey=qt.QShortcut(qt.QKeySequence('F11'),self.win)
        self.fullKey.connect('activated()',lambda:self.safe(self.toggle_large))
        self.shortcuts.append(self.fullKey)
        self.esc.connect('activated()',lambda:self.safe(self.toggle_large) if self.large else None)
        self.shortcuts.append(self.esc)
        self.home=self.btn(h,'К ROI',self.home_roi)
        self.home.setToolTip('Вернуться к середине области перелома')
        for key,d in [('Left',-1),('Right',1),('Up',-1),('Down',1)]:
            sh=qt.QShortcut(qt.QKeySequence(key),self.win)
            sh.connect('activated()',lambda d=d:self.safe(lambda:self.navigate(d)) if self.page>0 else None)
            self.shortcuts.append(sh)
        for sl in [self.slider,self.resultSlider]:
            sl.setSingleStep(1)
            sl.setPageStep(1)
        self.radius.connect('valueChanged(double)',lambda *_:self.safe(self.set_brush_size))

        self.only=self.btn(h,"Только КТ",self.only_ct,toggle=True)
        self.showList=qt.QComboBox()
        self.showList.addItem("Слои…")
        self.showList.connect("activated(int)",lambda i:self.safe(lambda:self.toggle_overlay(i)))
        h.addWidget(self.showList)
        self.window=qt.QComboBox()
        self.window.addItems(['Кость','Металл','Мягче'])
        h.addWidget(self.window)
        self.window.connect("currentIndexChanged(int)",lambda *_:self.safe(self.draw))
        self.setup_top()
        self.visible={k:k!='BV' for k in COL}
        self.visible['Metal']=True
        self.editMissing=False
        self.visible['AutoCallusBV']=False
        self.set_options()
        self.timer=qt.QTimer(self.win)
        self.timer.setInterval(110)
        self.timer.connect("timeout()",self.tick)
        self.penclock=qt.QTimer(self.win)
        self.penclock.setInterval(22)
        self.penclock.connect('timeout()',lambda:self.safe(self.motion))
        self.win.connect('destroyed(QObject*)',lambda *_:self.shutdown())
        self.view(-1)
        self.ready=True
        self.scan()
        if len(self.options)==1 and self.code.text:self.safe(self.attach)
        self.timer.start()

    def btn(self,p,title,call,style='',toggle=False):
        b=qt.QPushButton(title)
        b.setAutoDefault(False)
        b.setCheckable(toggle)
        if style:b.setObjectName(style)
        b.connect("clicked()",lambda:self.safe(call))
        p.addWidget(b)
        return b

    def msg(self,text,error=False):
        self.info.setText(str(text))
        self.notice.setText('  '+str(text).replace('\n','  '))
        self.notice.setToolTip(str(text))
        self.notice.setStyleSheet("color:#913500;background:#ffecd9;" if error else "color:#09594e;background:#def2ef;")
        self.info.setStyleSheet("padding:8px; border-radius:6px; color:#84350e;background:#ffecd9;" if error else "padding:8px; border-radius:6px; color:#125f57;background:#e2f3ee;")
        print("[Rabbit CT 2.2]",text)

    def safe(self,fn):
        if not self.ready or self.busy:return
        self.busy=True
        try:
            if self.page==1 and not self.drag and not self.pending:self.pull_live()
            fn()
        except Exception as e:
            if not isinstance(e,ValueError):traceback.print_exc()
            self.msg(str(e) or type(e).__name__,True)
            if isinstance(e,PolygonIssue):
                self.selectedHandles=e.ids
                if self.page==1:self.draw()
        finally:
            self.busy=False
            self.sync_controls()

    def setup_top(self):
        # Moving the original widgets avoids a second undo stack, layer index or brush size.
        v=qt.QVBoxLayout(self.top)
        v.setContentsMargins(0,0,0,0)
        v.setSpacing(3)
        self.topRows=[row(v) for _ in range(3)]
        for layout in self.topRows:layout.setSpacing(4)
        self.idLabel=label(self.topRows[0],"","title")
        self.idLabel.setWordWrap(False)
        self.idLabel.setMaximumWidth(110)
        self.bindings=[]
        def pin(old,new,widgets):
            for w in widgets:
                self.bindings.append((old,int(old.indexOf(w)),w,self.topRows[new]))
        pin(self.tabsRow,0,self.tabs)
        pin(self.saveRow,0,[self.u,self.r,self.savebtn])
        pin(self.headRow,0,[self.collapse,self.change])
        pin(self.under,0,[self.home,self.only,self.showList,self.window,self.bigBtn])
        pin(self.editLayout,1,[self.layers,self.toolsBox])
        pin(self.doneRow,1,[self.done,self.clearSlice])
        pin(self.editLayout,1,[self.fillbtn,self.nextbtn])
        pin(self.editLayout,2,[self.loc])
        pin(self.slideRow,2,[self.slider])
        pin(self.editLayout,2,[self.quick])
        pin(self.autoRow,2,[self.showMissing])
        pin(self.findRow,2,[self.findMissing,self.nextMissing])
        pin(self.reviewParent,2,[self.findUncertain])
        self.shortMode=None
        self.baseTexts=[(w,w.text) for w in [*self.tabs,self.savebtn,self.u,self.r,self.change,self.home,self.only,self.fillbtn,self.done]]
        self.topOn=False
        self.top.hide()
        self.notice.hide()
        self.loc.setWordWrap(False)
        self.showList.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.showList.setMinimumContentsLength(5)
        self.showList.setMinimumWidth(84)
        self.showList.view().setMinimumWidth(235)
        self.layers.view().setMinimumWidth(185)
        self.layers.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.layers.setMinimumContentsLength(10)
        self.layers.setMinimumWidth(146)
        self.loc.setToolTip("Колесо листает срезы. Shift + щелчок совмещает окна.")
        self.done.setToolTip("Замкнуть контур. Можно щёлкнуть правой кнопкой.")
        self.autoVolume=label(self.topRows[2],"","small")
        self.autoVolume.setWordWrap(False)
        self.autoVolume.setAlignment(qt.Qt.AlignRight | qt.Qt.AlignVCenter)
        self.autoVolume.setMaximumWidth(240)
        self.autoVolume.hide()

    def move_controls(self,on):
        if on==self.topOn:return
        self.topOn=on
        if on:
            for old,ix,w,new in self.bindings:
                new.addWidget(w,1 if w is self.slider else 0)
                w.show()
        else:
            for old,ix,w,new in sorted(self.bindings,key=lambda x:x[1]):
                old.insertWidget(ix,w,1 if w is self.slider else 0)
                w.show()
        self.top.setVisible(on)
        self.notice.setVisible(on)
        self.footer.setVisible(not on)
        self.toolbar_state()

    def toolbar_state(self):
        active=self.topOn
        if not active:
            self.tight_toolbar(2000)
            self.done.show()
            self.nextbtn.setText({'ROI':'К металлу','Metal':'К кортикалу'}.get(self.layer,'К результату')+'  →')
            self.clearSlice.setText("Сбросить точки" if self.pending else "Очистить срез")
            self.findMissing.setText("Где больше авто?")
            self.findUncertain.setText("К участкам «Неясно»  →")
            return
        roi=self.layer=='ROI'
        self.idLabel.setText(self.animal)
        self.idLabel.setToolTip(self.head.text)
        self.done.setVisible(self.tool=='Точки' or roi)
        self.findMissing.setText("Максимум авто")
        self.findUncertain.setText("К «Неясно»")
        self.showMissing.setVisible(not roi)
        self.findMissing.setVisible(not roi)
        self.nextMissing.setVisible(not roi)
        self.autoVolume.setVisible(not roi and self.showMissing.checked and self.right.width>=1190)
        self.autoVolume.setText('Авто  '+str(self.missingStats.text).split('\n')[-1].replace('Всего ','' )+'   ')
        self.autoVolume.setToolTip(self.missingStats.toolTip)
        self.loc.setToolTip(self.guide.text)
        self.layers.setToolTip(self.editHelp.text)
        if roi:self.findUncertain.hide()
        if self.shortMode:
            if self.large and self.shortMode==2:self.bigBtn.setText("Esc")
            self.nextbtn.setText({'ROI':'Металл →' ,'Metal':'Кортикал →'}.get(self.layer,'Итог →'))
            self.clearSlice.setText("Сброс" if self.pending else "Очистить")
            self.clearSlice.setToolTip("Сбросить незамкнутые точки" if self.pending else "Очистить этот срез выбранного слоя")
        else:
            self.nextbtn.setText({'ROI':'К металлу','Metal':'К кортикалу'}.get(self.layer,'К результату')+'  →')
            self.clearSlice.setText("Сбросить точки" if self.pending else "Очистить срез")

    def tight_toolbar(self,width):
        level=2 if width<1020 else (1 if width<1360 else 0)
        if level==self.shortMode:return
        self.shortMode=level
        tiny=level==2
        if level:
            captions=['Линии','Разметка','Итог','.mrb' if tiny else 'Сохранить','↶','↷','КТ…','К ROI','Только КТ','Заполнить','Замкнуть']
            for (w,original),short in zip(self.baseTexts,captions):
                w.setText(short)
                if w not in (self.u,self.r) and not w.toolTip:w.setToolTip(original)
        else:
            for w,title in self.baseTexts:w.setText(title)
        self.top.setStyleSheet("QPushButton, QComboBox, QDoubleSpinBox {font-size:12px;padding:4px 3px;}" if tiny else "")
        self.layers.setMinimumWidth(114 if tiny else 148)
        self.showList.setMinimumWidth(73 if tiny else 86)
        self.radius.setMinimumWidth(76 if tiny else 90)
        self.idLabel.setMaximumWidth(49 if tiny else 115)
        self.collapse.setText("Slicer" if tiny else ("Два среза" if self.compact else "В Slicer"))
        self.u.setMinimumWidth(29 if level else 0)
        self.r.setMinimumWidth(29 if level else 0)
        for w in [self.u,self.r,self.change,self.savebtn,self.collapse]:
            w.setSizePolicy(qt.QSizePolicy.Fixed if level else qt.QSizePolicy.Minimum,qt.QSizePolicy.Fixed)
        self.change.setVisible(not tiny and self.page>=0)
        if self.topOn:self.bigBtn.setText("Esc" if self.large and tiny else ("Назад · Esc" if self.large else "Крупно"))


    def layout_size(self):
        screen=self.win.screen() or slicer.app.screens()[0]
        area=screen.geometry if self.large else screen.availableGeometry
        W,H=area.width(),area.height()
        wide=self.page==1 and not self.compact
        duo=self.page in (1,2) and not self.compact
        if not wide:self.solo=None
        for i,pane in enumerate(self.paneWidgets):
            pane.setVisible(self.solo in (None,i))
            button=self.expandButtons[i]
            button.setIcon(self.win.style().standardIcon(qt.QStyle.SP_TitleBarMaxButton if self.solo is None else qt.QStyle.SP_TitleBarNormalButton))
            button.setToolTip("Развернуть этот срез на весь экран" if self.solo is None else "Снова показать два среза рядом")
            button.setAccessibleName(button.toolTip)
        self.win.setMinimumSize(0,0)
        self.win.setMaximumSize(16777215,16777215)
        if not duo:
            self.win.setFixedWidth(396)
            self.win.resize(396,self.height if self.page>0 else min(self.height,740 if self.page==0 else 618))
        else:
            # Inscribe two equal square canvases. No scaling of native volume or brush units.
            width=W-(26 if self.large else 46)-(0 if wide else 384)
            h=H-(0 if self.large else 60)-(198 if wide else 135)
            side=max(294,min(width//2 if self.solo is None else width,h))
            self.change_side(side)
            if self.solo is not None:self.right.setFixedWidth(W-16)
            if wide:self.tight_toolbar(self.right.width)
            # Update the native Qt minimum before shrinking from a larger display.
            self.win.layout().activate()
            extra=(210 if wide else 132)
            if not self.large:
                self.regularSide=side
                self.win.resize(2*side+(26 if wide else 410),max(side+extra,0 if wide else self.height))
            self.toolbar_state()
        if not self.large:
            x=max(area.x(),min(self.win.x,area.x()+W-self.win.width-5))
            y=max(area.y()+32,min(self.win.y,area.y()+H-self.win.height-8))
            if wide:
                x=area.x()+max(0,(W-self.win.width)//2)
                y=area.y()+max(32,(H-self.win.height+24)//2)
            self.win.move(x,y)

    def view(self,i):
        if self.large and (i!=1 or self.compact):
            self.large=False
            self.esc.setEnabled(False)
            self.bigBtn.setText("Крупно")
            self.win.showNormal()
        self.page=i
        self.stack.setCurrentIndex(i+1)
        self.move_controls(i==1 and not self.compact)
        self.panel.setVisible(not self.topOn)
        self.right.setVisible(i in (1,2) and not self.compact)
        self.collapse.setVisible(i in (1,2))
        self.collapse.setText("Два среза" if self.compact else "В Slicer")
        self.bar.setVisible(i>=0)
        self.change.setVisible(i>=0 and not (self.topOn and self.shortMode==2))
        self.sync_controls()
        self.layout_size()

    def scan(self):
        self.options=[n for n in slicer.util.getNodesByClass('vtkMRMLScalarVolumeNode') if n.GetClassName()=='vtkMRMLScalarVolumeNode' and n.GetImageData()]
        self.volumes.clear()
        for v in self.options:self.volumes.addItem(v.GetName()+'   ·   '+' × '.join(map(str,v.GetImageData().GetDimensions())))
        self.pick_id()
        self.msg('Загрузите КТ или сцену .mrb и обновите список.' if not self.options else "Разметка сохраняется в сцене. Для продолжения оставьте прежний ID.")

    def pick_id(self):
        if not hasattr(self,'code'):return
        idx=self.volumes.currentIndex
        names=set()
        if idx>=0 and idx<len(self.options):
            vol=self.options[idx]
            for n in slicer.util.getNodesByClass("vtkMRMLMarkupsLineNode"):
                for p in (PREFIX,PREV_PREFIX,'RabbitCT.'):
                    if n.GetAttribute(p+'role')=='axis' and n.GetNodeReferenceID(p+'CT')==vol.GetID():
                        names.add(n.GetAttribute(p+'ID'))
        self.code.setText(next(iter(names)) if len(names)==1 else '')

    def change_ct(self):
        self.no_pending()
        self.stop()
        self.poll()
        self.hide_output()
        for n in self.nodes.values():show(n,False)
        self.hide_live()
        self.vol=None
        self.nodes={}
        self.head.setText("Rabbit CT")
        self.view(-1)
        self.scan()

    def attach(self):
        idx=self.volumes.currentIndex
        require(0<=idx<len(self.options),"Сначала загрузите том КТ.")
        v=self.options[idx]
        self.alive(v)
        ident=self.code.text.upper().strip()
        require(re.fullmatch("R[0-9]{1,6}",ident),"Введите номер, например R31.")
        A=geometry(v)
        a=slicer.util.arrayFromVolume(v)
        self.hash=digest(a)
        old,prev,now={},{},{}
        hide=[]
        for n in slicer.util.getNodesByClass("vtkMRMLNode"):
            for prefix,d in [('RabbitCT.',old),(PREV_PREFIX,prev),(PREFIX,now)]:
                if n.GetAttribute(prefix+'ID')!=ident:continue
                k=n.GetAttribute(prefix+'role')
                if n.IsA("vtkMRMLDisplayableNode"):hide.append(n)
                if k not in list(EN)+['c0','c1','c2','c3','c4','metal','callusInput','outputs','layers','live20','guides20','result20','layers20','live19','guides19','result19','layers19']:continue
                require(n.GetNodeReferenceID(prefix+'CT')==v.GetID() and k not in d,"Откройте одну сцену для этого ID. Обнаружен другой том или копия разметки.")
                d[k]=n
        source,sourcePrefix=(now,PREFIX) if 'axis' in now else (prev,PREV_PREFIX)
        record=source['axis'].GetAttribute(sourcePrefix+'data') if 'axis' in source else None
        if record:
            state=unpack(record)
            require(self.hash==source['axis'].GetAttribute(sourcePrefix+'ctHash') and
                    np.allclose(A,np.asarray(state['aff']),rtol=0,atol=1.e-6),"Сохранённая разметка относится к другому тому КТ.")
            for k in EN:
                if k in source:state["lines"][k]=readpoints(source[k])
            if sourcePrefix==PREV_PREFIX:
                state.update(roi_mode=('axis' if state['roi'] or any(len(v) for v in state['raw'].values()) else 'fracture'),half_mm=2.)
        else:state=load_previous(old,v,A,a)
        self.stop()
        self.vol=v
        self.animal=ident
        self.A=A
        self.data=a
        state['aff']=A.tolist()
        self.nodes={k:(now[k] if k in now else line_node(v,ident,k)) for k in EN}
        self.state=state
        self.history=[]
        self.redoStack=[]
        self.result=None
        self.outseg=now.get('result20')
        self.workseg=now.get('layers20')
        self.live=now.get('live20')
        self.guides=now.get('guides20')
        self.sig={}
        self.liveIDs={}
        self.attached={}
        self.snapView={}
        self.cross=None
        self.fastImage={}
        self.pane=0
        self.solo=None
        self.editor=None
        self.baseSignature=None
        self.initialFit=True
        self.lastTool=None
        self.cache={}
        self.nativeIndex=None
        self.reset_pen()
        self.editMissing=False
        self.visible['BV']=False
        self.layer='ROI'
        self.editlayer='ROI'
        self.index=last_plane(state)//2
        self.activeLine=next((k for k in EN if len(state['lines'][k])<2),'axis')
        for n in hide:show(n,False)
        self.write_lines()
        self.persist()
        self.head.setText(ident+'  ·  '+'×'.join(f"{x:g}".replace('.',',') for x in v.GetSpacing())+' мм')
        self.head.setStyleSheet('font-size:15px;font-weight:600;color:#10344a;')
        self.view(0)
        self.reset_views()
        self.paint_lines()
        if all(len(l)==2 for l in state['lines'].values()):
            if roi_ready(state):
                self.layer=self.editlayer='Cortex'
                self.state['lastLayer']='Cortex'
                self.switch(1)
                self.msg("Рисуйте кортикал в любом окне. Мозоль рассчитывается автоматически. Shift + щелчок совмещает срезы.")
            else:self.msg("Четыре линии загружены. Можно сразу перейти к разметке.")
        else:self.msg("Нажмите на название линии, затем поставьте две точки на КТ в Slicer.")

    def alive(self,n=None):
        n=n if n is not None else self.vol
        require(n is not None and slicer.mrmlScene.IsNodePresent(n)>0,"Сцена закрыта. Выберите КТ заново.")

    def reset_views(self):
        self.alive()
        self.stop()
        lm=slicer.app.layoutManager()
        lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        slicer.util.setSliceViewerLayers(background=self.vol,foreground=None,label=None)
        for t,orient in [('Red','Axial'),('Green','Coronal'),('Yellow','Sagittal')]:
            w=lm.sliceWidget(t)
            w.mrmlSliceNode().SetOrientation(orient)
            w.sliceLogic().FitSliceToAll()
        if len(self.state['lines']['fracture'])==2:self.focus_line('fracture')
        self.msg("Выберите линию. Её точки можно перемещать прямо на КТ.")

    def focus_line(self,k):
        xyz=np.mean(self.state['lines'][k],axis=0)
        for t in ('Red','Green','Yellow'):
            sw=slicer.app.layoutManager().sliceWidget(t)
            if not sw:continue
            n=sw.mrmlSliceNode()
            n.JumpSliceByCentering(*xyz)
            x,y,z=n.GetFieldOfView()
            factor=29/max(min(x,y),1e-4)
            n.SetFieldOfView(x*factor,y*factor,z)
            n.UpdateMatrices()

    def hide_output(self):
        show(self.outseg,False)
        self.remove_preview()
        if getattr(self,'workseg',None):show(self.workseg,False)

    def remove_preview(self):
        if self.preview is not None and slicer.mrmlScene.IsNodePresent(self.preview):
            slicer.mrmlScene.RemoveNode(self.preview)
        self.preview=None

    def write_views(self,full=False):
        if self.cross is None:return
        lm=slicer.app.layoutManager()
        pos=world(self.cross,self.A)
        if full:
            app=slicer.app.applicationLogic()
            if hasattr(app,'SetIntersectingSlicesEnabled'):
                app.SetIntersectingSlicesEnabled(app.IntersectingSlicesVisibility,True)
        for t,d in self.planes.items():
            w=lm.sliceWidget(t)
            if not w:continue
            n=w.mrmlSliceNode()
            if full:
                mat=n.GetSliceToRAS()
                for r in range(3):
                    for j in range(3):mat.SetElement(r,j,float(self.ori[d][r,j]))
                n.UpdateMatrices()
                n.JumpSliceByCentering(*pos)
            else:
                q=slicer.util.arrayFromVTKMatrix(n.GetSliceToRAS())
                if abs(self.ax[:,d]@q[:3,2])<.99999:continue
                if abs((pos-q[:3,3])@q[:3,2])>1.e-5:n.JumpSliceByOffsetting(*pos)
            self.snapView[t]=float(n.GetSliceOffset())

    def read_views(self):
        if self.cross is None:return
        moved=[]
        for t,d in self.planes.items():
            sw=slicer.app.layoutManager().sliceWidget(t)
            if not sw:continue
            n=sw.mrmlSliceNode()
            off=float(n.GetSliceOffset())
            if abs(off-self.snapView.get(t,1e9))<1e-5:continue
            self.snapView[t]=off
            q=slicer.util.arrayFromVTKMatrix(n.GetSliceToRAS())
            if abs(self.ax[:,d]@q[:3,2])<.99999:continue
            k=int(np.clip(np.rint(world(q[:3,3],self.inv)[d]),0,self.sizes[d]-1))
            if self.cross[d]!=k:
                self.cross[d]=k
                moved.append(d)
        if moved:
            if len(moved)==1:
                self.focus_native(moved[0])
            self.use(self.pane)
            self.sliders()
            # Read pending native edits before redrawing either copy.
            self.pull_live()
            self.draw()

    def hide_live(self):
        show(self.live,False)
        show(self.guides,False)

    def live_stamp(self):
        if not self.live or not self.liveIDs:return {}
        if not slicer.mrmlScene.IsNodePresent(self.live):return {}
        sg=self.live.GetSegmentation()
        stamp={}
        for k,sid in self.liveIDs.items():
            seg=sg.GetSegment(sid)
            if not seg:continue
            rep=seg.GetRepresentation('Binary labelmap')
            stamp[k]=(rep.GetAddressAsString(''),rep.GetMTime(),tuple(rep.GetExtent()),seg.GetLabelValue()) if rep else None
        return stamp

    def live_visible(self):
        if self.page!=1 or self.layer=='ROI':return
        for node,keys in ((self.live,('Metal',*CAL_RAW)),(self.guides,('ROI','Guard','CallusBV','AutoCallusBV'))):
            if not node:continue
            d=node.GetDisplayNode()
            for k in keys:
                sid=self.liveIDs[k] if node==self.live else sid_for(node,k)
                want=self.visible.get('CallusROI' if k=='CallusBV' else k,False) and not self.only.checked
                if k=='CallusROI':want=want and self.layer=='CallusROI'
                if k=='CallusBV':want=want and self.layer!='CallusROI'
                if bool(d.GetSegmentVisibility(sid))!=want:d.SetSegmentVisibility(sid,want)
            if not d.GetVisibility():show(node,True)

    def push_live(self):
        if self.inSync or self.page!=1 or self.layer=='ROI':return
        self.inSync=True
        try:
            fresh=False
            for attr,role,title,keys in [('live','live20','Edit',('Metal','Cortex','CallusROI','Uncertain')),
                                         ('guides','guides20','ROI',('ROI','Guard','CallusBV','AutoCallusBV'))]:
                node=getattr(self,attr)
                if not node or not slicer.mrmlScene.IsNodePresent(node):
                    node=create_seg(self.vol,f"RCT20 {self.animal} | {title}")
                    tag(node,self.vol,self.animal,role)
                    setattr(self,attr,node)
                    if attr=='live':self.liveIDs={}
                    for key in keys:self.attached.pop(key,None)
                disp=node.GetDisplayNode()
                if attr=='guides' and 'AutoCallusBV' not in self.attached:
                    # Only the obsolete overlay in this application's generated guide is retired.
                    sg=node.GetSegmentation()
                    prior=sg.GetSegmentIdBySegmentName('Undefined')
                    if prior:sg.RemoveSegment(prior)
                if not self.attached or any(k not in self.attached for k in keys):
                    disp.SetVisibility2DFill(attr=='live')
                    disp.SetOpacity2DFill(.18)
                    disp.SetOpacity2DOutline(1.)
                    disp.SetVisibility2DOutline(True)
                    disp.SetVisibility3D(False)
                    if hasattr(disp,'SetSliceIntersectionThickness'):disp.SetSliceIntersectionThickness(1)
                for k in keys:
                    a=self.controls_for(k)
                    if self.attached.get(k) is a:continue
                    sg=node.GetSegmentation()
                    sid=sg.GetSegmentIdBySegmentName(k)
                    if not sid:sid=add_mask(node,self.vol,k,a)
                    elif not np.array_equal(self.attached.get(k),a):
                        slicer.util.updateSegmentBinaryLabelmapFromArray(a.astype('uint8'),node,sid,self.vol)
                    if attr=='live':
                        self.liveIDs[k]=sid
                        fresh=True
                    self.attached[k]=a
            if fresh:self.sig=self.live_stamp()
            self.live_visible()
        finally:self.inSync=False

    def set_brush_size(self):
        if self.page!=1 or not self.editor or self.layer=='ROI':return
        e=self.editor
        if e.segmentationNode()!=self.live:return
        f=e.activeEffect()
        if f and f.name in ('Paint','Erase'):
            f.setCommonParameter("BrushSphere","0")
            f.setCommonParameter("BrushDiameterIsRelative","0")
            f.setCommonParameter("BrushAbsoluteDiameter",str(self.radius.value))
            if f.name=='Erase':f.setParameter('EraseAllSegments','0')

    def arm(self):
        if self.page!=1 or self.layer=='ROI' or not self.live:return
        self.inSync=True
        try:
            if slicer.util.mainWindow() and slicer.util.selectedModule()!='SegmentEditor':
                slicer.util.selectModule('SegmentEditor')
            e=slicer.modules.segmenteditor.widgetRepresentation().self().editor
            self.editor=e
            e.setActiveEffect(None)
            if hasattr(e,"setAutoShowSourceVolumeNode"):
                if not hasattr(self,'autoSource'):self.autoSource=bool(e.autoShowSourceVolumeNode)
                e.setAutoShowSourceVolumeNode(False)
            if e.segmentationNode()!=self.live:e.setSegmentationNode(self.live)
            e.setSourceVolumeNode(self.vol)
            e.setCurrentSegmentID(self.liveIDs[self.layer])
            p=e.mrmlSegmentEditorNode()
            p.SetMaskMode(slicer.vtkMRMLSegmentationNode.EditAllowedEverywhere)
            p.SetSourceVolumeIntensityMask(False)
            p.SetOverwriteMode(slicer.vtkMRMLSegmentEditorNode.OverwriteNone)
            if self.tool!='Точки' and not self.only.checked and self.visible.get(self.layer,False):
                e.setActiveEffectByName('Erase' if self.tool=='Ластик' else 'Paint')
                self.set_brush_size()
            self.lastTool=self.read_tool()
            self.write_views(not self.started)
            self.live_visible()
        finally:self.inSync=False

    def read_tool(self):
        e=self.editor
        if not e or e.segmentationNode()!=self.live:return None
        f=e.activeEffect()
        return e.currentSegmentID(),(f.name if f else '')

    def pull_live(self):
        if self.page!=1 or self.layer=='ROI' or self.inSync or not self.liveIDs or not self.vol:return
        if not slicer.mrmlScene.IsNodePresent(self.live):
            self.live=None
            self.liveIDs={}
            self.push_live()
            self.arm()
            return
        now=self.live_stamp()
        tool=self.read_tool()
        keys=[k for k in self.liveIDs if now.get(k)!=self.sig.get(k)]
        changed=False
        if set(self.liveIDs)!=set(now):
            for key in self.liveIDs:self.attached.pop(key,None)
            self.push_live()
            self.arm()
            self.msg("Рабочий сегмент восстановлен. Для очистки используйте ластик.",True)
            return
        if keys:
            s=copy.deepcopy(self.state)
            roi=self.controls_for('ROI')
            for k in keys:
                a=read_mask(self.live,self.liveIDs[k],self.vol)
                clipped=a&roi
                self.attached[k]=a
                before=self.controls_for(k)
                if np.array_equal(before,clipped):continue
                changed=True
                lm=slicer.app.layoutManager()
                for name,dd in self.planes.items():
                    sw=lm.sliceWidget(name)
                    if not sw or not sw.sliceView().underMouse():continue
                    xyz=np.array(np.nonzero(before^clipped)[::-1]).T
                    self.cross=xyz[np.argmin(np.sum((xyz-xyz.mean(axis=0))**2,axis=1))].copy()
                    self.focus_native(dd)
                    self.use(self.pane)
                    self.sliders()
                    self.write_views()
                    break
                if k=='Metal':
                    for name,v in [('metalOn',True),('metalOff',False)]:
                        dst=expand(s[name],self.data.shape)
                        dst[roi]=(clipped[roi]==v)&((self.data[roi]>=UPPER)!=v)
                        s[name]=nonempty(dst)
                else:
                    dst=expand(s['raw'][k],self.data.shape)
                    dst[roi]=clipped[roi]
                    new=nonempty(dst)
                    old=s['raw'][k]
                    mark_changes(s,k,np.setdiff1d(new,old),np.setdiff1d(old,new))
                    s['raw'][k]=new
                    pos=np.nonzero(before^clipped)[::-1]
                    spans=[np.unique(ix) for ix in pos]
                    d=self.dim if len(spans[self.dim])==1 else int(np.argmin([len(ix) for ix in spans]))
                    self.book(s,d)
                    self.protect(s,k,dict(enumerate(spans)))
                    ids=set(map(int,spans[d]))
                    s['manual'][k]=sorted(set(s['manual'][k])|ids)
                    s['auto'][k]=sorted(set(s['auto'][k])-ids)
            if changed:
                self.commit(s,"Slicer · "+", ".join(TITLES[k] for k in keys))
                self.msg("Правка из Slicer учтена в ROI. Можно отменить.")
            self.push_live()
            self.sig=self.live_stamp()
        if tool and tool[1] and tool!=self.lastTool and not self.pending and not self.drag:
            self.lastTool=tool
            key=next((k for k,sid in self.liveIDs.items() if sid==tool[0]),None)
            if key:
                if self.layer!=key:
                    self.layer=self.editlayer=key
                    self.state['lastLayer']=key
                    self.visible[key]=True
                    self.only.setChecked(False)
                if tool[1] in ('Paint','Erase'):self.tool='Кисть' if tool[1]=='Paint' else 'Ластик'
                self.set_options()
                self.sync_controls()
                changed=True
        if changed:self.draw()

    def paint_lines(self):
        for k,n in self.nodes.items():
            show(n,self.page==0)
            d=n.GetDisplayNode()
            col=(.99,.53,.10) if k==self.activeLine else (.10,.75,.73)
            d.SetSelectedColor(*col)
            d.SetColor(*col)

    def persist(self):
        n=self.nodes['axis']
        n.SetAttribute(PREFIX+'data',pack(self.state))
        n.SetAttribute(PREFIX+'ctHash',self.hash)

    def write_lines(self):
        for k,n in self.nodes.items():
            if not close_points(readpoints(n),self.state['lines'][k]) or n.GetNumberOfControlPoints()!=len(self.state['lines'][k]):
                setpoints(n,self.state['lines'][k])

    def tick(self):
        if self.busy or not self.ready:return
        if not self.win.visible:
            if self.started:self.shutdown()
            return
        self.started=True
        if self.vol is None:return
        if not slicer.mrmlScene.IsNodePresent(self.vol) or not all(slicer.mrmlScene.IsNodePresent(n) for n in self.nodes.values()):
            self.vol=None
            self.nodes={}
            self.view(-1)
            self.scan()
            return
        if self.page in (1,2) and self.layer!='ROI' and not self.drag and not self.pending and not qt.QApplication.mouseButtons():
            self.busy=True
            try:
                if self.initialFit:
                    self.initialFit=False
                    self.write_views(True)
                self.read_views()
                if self.page==1:self.pull_live()
                self.liveError=None
            except Exception as e:
                if getattr(self,'liveError',None)!=str(e):
                    self.msg(str(e),True)
                    self.liveError=str(e)
                    traceback.print_exc()
            finally:self.busy=False
        if self.page==0 and not (qt.QApplication.mouseButtons() & qt.Qt.LeftButton):
            try:self.poll()
            except Exception as e:self.msg(str(e),True)

    def shutdown(self):
        if not self.ready:return
        self.ready=False
        if self.editor and hasattr(self,'autoSource'):
            try:self.editor.setAutoShowSourceVolumeNode(self.autoSource)
            except RuntimeError:pass
        self.remove_preview()
        self.timer.stop()
        self.penclock.stop()
        if self.vol is not None and slicer.mrmlScene.IsNodePresent(self.vol):
            if self.page==0:self.poll()
            elif self.page==1:
                try:self.pull_live()
                except Exception:traceback.print_exc()
            self.stop()

    def poll(self):
        if self.page!=0:return
        old=self.state['lines']
        live={k:readpoints(n) for k,n in self.nodes.items()}
        changed=[k for k in EN if not close_points(live[k],old[k])]
        if not changed:return
        k=changed[0]
        s=copy.deepcopy(self.state)
        s['lines']=live
        self.activeLine=k
        self.commit(s,LINE_NAMES[k],update=False)
        self.paint_lines()
        if len(live[k])==2:
            text="Готово. Для правки перетяните точку или выберите другую линию."
            if k in ('axis','fracture') and s['roi']:
                text="Контуры ROI перенесены в новые плоскости. Сверьте с КТ или нажмите «Отменить»."
            self.msg(text)
        else:self.msg("Поставьте вторую точку." if live[k] else "Выберите линию для постановки точек.")

    def choose_line(self,k):
        self.poll()
        self.stop()
        self.activeLine=k
        self.paint_lines()
        line=self.state['lines'][k]
        if len(line)==2:
            self.focus_line(k)
            self.msg("Перетащите конец линии. Для двух новых точек нажмите «Задать заново».")
        else:
            self.begin_input(self.nodes[k],False)
            self.msg(self.line_tip(k))
        self.sync_controls()

    def line_tip(self,k):
        if k.startswith('screw'):return "Первая точка у головки со стороны пластины. Вторая на самом кончике винта."
        if k=='axis':return "Две точки в центре диафиза по разные стороны перелома. Можно менять срез между щелчками."
        return "Отметьте два края перелома на продольном срезе. Ориентацию и отступ выберите ниже."

    def restart_line(self):
        self.poll()
        self.stop()
        k=self.activeLine
        s=copy.deepcopy(self.state)
        s['lines'][k]=[]
        self.commit(s,'Задать заново • '+LINE_NAMES[k])
        self.choose_line(k)

    def stop(self):
        a=slicer.app.applicationLogic()
        if a and a.GetInteractionNode():
            a.GetInteractionNode().SwitchToViewTransformMode()
            a.GetInteractionNode().SetPlaceModePersistence(0)
        if (slicer.util.mainWindow() or self.editor) and hasattr(slicer.modules,'segmenteditor'):
            editor=slicer.modules.segmenteditor.widgetRepresentation()
            if editor:
                try:editor.self().editor.setActiveEffect(None)
                except (RuntimeError,AttributeError):pass

    def refresh_slab(self):
        if self.state is None:return
        s=self.state
        mode=orient_mode(s)
        self.roiMode.blockSignals(True)
        self.roiOffset.blockSignals(True)
        try:
            self.roiMode.setCurrentIndex(ROI_CHOICES.index(mode))
            if abs(self.roiOffset.value-half_width(s))>1.e-6:
                self.roiOffset.setValue(half_width(s))
        finally:
            self.roiMode.blockSignals(False)
            self.roiOffset.blockSignals(False)
        hint=("Границы параллельны линии перелома. Отступ по перпендикуляру." if mode=='fracture'
              else "Отступ от середины линии перелома вдоль оси кости, как в версии 1.9.")
        self.slabInfo.setText('Ширина '+mmstr(2*half_width(s))+' мм. '+hint)
        for i,b in enumerate(self.zbuttons):
            z=level_mm(s,i*last_plane(s)//4)
            b.setText(('+' if z>0 else '')+mmstr(z)+(' мм' if i==2 else ''))
            b.setChecked(self.index==i*last_plane(s)//4)

    def set_roi_choice(self):
        if self.page!=0 or self.state is None:return
        mode=ROI_CHOICES[self.roiMode.currentIndex]
        h=round(float(self.roiOffset.value),2)
        if mode==orient_mode(self.state) and abs(h-half_width(self.state))<1e-8:return
        self.no_pending()
        self.stop()
        self.poll()
        s=copy.deepcopy(self.state)
        previous=bool(s['roi'])
        set_slab(s,mode,h)
        self.commit(s,"Параметры ROI")
        if s['roi']:
            self.msg("Восстановлены контуры для выбранной ROI. Разметка тканей привязана к КТ.")
        elif previous:
            self.msg("Для новой ROI обведите края. Чтобы вернуть прежние контуры, выберите прежние параметры или «Отменить».")
        else:self.msg(slab_name(s)+". Расстояние указано в каждую сторону.")

    def roi_z(self):
        return level_mm(self.state,self.index)

    def sync_controls(self):
        for i,b in enumerate(self.tabs):b.setChecked(self.page==i)
        if self.page<0:return
        self.update_choices()
        if self.page==0 or (self.page==1 and self.layer=='ROI'):self.refresh_slab()
        self.u.setEnabled(bool(self.history or self.pending))
        self.r.setEnabled(bool(self.pendingRedo) or (bool(self.redoStack) and not self.pending))
        self.u.setToolTip("Отменить • последняя точка" if self.pending else (self.history[-1][1] if self.history else "Пока нечего отменять"))
        self.r.setToolTip('Вернуть точку' if self.pendingRedo else (self.redoStack[-1][1] if self.redoStack else 'Пока нечего возвращать'))
        for k,b in self.linebuttons.items():
            b.setText(LINE_NAMES[k]+'    ·    '+str(len(self.state['lines'][k]))+'/2')
            b.setChecked(k==self.activeLine)
        self.tip.setText(self.line_tip(self.activeLine))
        if self.page==1 and hasattr(self,'nativeIndex'):
            n=self.index if self.layer=='ROI' else self.nativeIndex
            if n is not None and self.pending and self.slider.value!=n:
                self.slider.blockSignals(True)
                self.slider.setValue(n)
                self.slider.blockSignals(False)
        self.restart.setEnabled(bool(self.state['lines'][self.activeLine]))
        if self.page==1:
            self.clearSlice.setEnabled((0<=self.index<=last_plane(self.state)) if self.layer=='ROI' else True)
            self.layers.setCurrentIndex(list(TITLES).index(self.layer))
            self.done.setEnabled(len(self.pending)>=3)
            self.clearSlice.setText("Сбросить точки" if self.pending else "Очистить срез")
            self.fillbtn.setVisible(self.layer!='Metal')
            self.toolsBox.setVisible(self.layer!='ROI')
            self.radius.setVisible(self.tool!='Точки')
            self.quick.setVisible(self.layer=='ROI')
            self.reviewBox.setVisible(self.layer!='ROI' or roi_ready(self.state))
            if self.layer=='ROI':
                self.missingStats.setText("Поиск откроет слой ткани")
                self.showMissing.setEnabled(False)
                self.findMissing.setEnabled(True)
                self.nextMissing.setEnabled(True)
                self.findUncertain.hide()
            for t,b in self.tools.items():b.setChecked(t==self.tool)
            self.nextbtn.setText({'ROI':'К металлу','Metal':'К кортикалу'}.get(self.layer,'К результату')+'  →')
            for i,b in enumerate(self.zbuttons):b.setChecked(self.index==i*last_plane(self.state)//4)
        self.toolbar_state()

    def commit(self,state,title,update=True):
        if state['normal'] is None and len(state['lines']['axis'])==2:
            a,b=np.array(state['lines']['axis'])
            if np.linalg.norm(b-a)>.1:state['normal']=unit(b-a).tolist()
        self.history.append((self.state,title))
        self.history=self.history[-45:]
        self.redoStack=[]
        self.replace_state(state,update)

    def replace_state(self,state,update=True):
        old=self.state
        # The physical ROI, screw mask and CT view do not change when a brush touches a tissue label.
        keep={}
        slabChanged=roi_id(state)!=roi_id(old)
        if slabChanged:
            self.baseSignature=None
            self.index=last_plane(state)//2
            self.nativeIndex=None
            self.layer=self.editlayer='ROI'
            self.anchorBounds=(0,last_plane(state))
        if (not slabChanged and self.page==1 and old['lines']==state['lines'] and old['normal']==state['normal']
            and old['roi'].keys()==state['roi'].keys() and all(np.array_equal(state['roi'][k],q) for k,q in old['roi'].items())):
            keep={k:v for k,v in self.cache.items() if k in ('region','plan','key','image')}
            if all(np.array_equal(state[k],old[k]) for k in ('metalOn','metalOff')) and 'display' in self.cache:
                touched={k for k in CAL_RAW if not np.array_equal(old['raw'][k],state['raw'][k])}
                # All three tissue layers contribute to the derived mask. Clear cached
                # paths as well as voxels, including after undo, fill and native edits.
                if touched:touched.update(('AutoCallusBV','CallusBV'))
                keep['display']={k:a for k,a in self.cache['display'].items() if k not in touched}
                keep.update({k:v for k,v in self.cache.items() if isinstance(k,tuple) and k[0]=='paths' and k[-1] not in touched})
        self.state=state
        self.result=None
        self.cache=keep
        if 'region' not in keep:self.fastImage={}
        self.hide_output()
        if self.outseg:self.outseg.SetAttribute(PREFIX+'status','stale')
        if self.workseg:self.workseg.SetAttribute(PREFIX+'status','stale')
        if update:self.write_lines()
        self.persist()
        self.sync_controls()

    def undo(self,forward):
        if self.pending or (self.pendingRedo and forward):
            if forward and self.pendingRedo:self.pending.append(self.pendingRedo.pop())
            elif not forward:self.pendingRedo.append(self.pending.pop())
            self.selectedHandles=[]
            self.draw()
            self.sync_controls()
            return
        self.pendingRedo=[]
        self.poll()
        self.stop()
        src,dest=(self.redoStack,self.history) if forward else (self.history,self.redoStack)
        if not src:return
        s,title=src.pop()
        dest.append((self.state,title))
        self.replace_state(s)
        if self.page!=0:
            try:axes(s)
            except ValueError:self.switch(0)
            else:
                if not all(len(l)==2 for l in s['lines'].values()):self.switch(0)
                else:
                    if not roi_ready(s):self.layer=self.editlayer='ROI'
                    self.switch(1)
        self.msg(("Возвращено • " if forward else "Отменено • ")+title)

    def no_pending(self):
        require(not self.pending,"Замкните контур правой кнопкой или нажмите «Сбросить точки».")


    def begin_input(self,node,multiple):
        # On Slicer 5.12.4 MarkupsLogic.StartPlaceMode resets the type to Fiducial.
        # Keep BOTH the target ID and its true class active. A single placement
        # of a line accepts both endpoints, then the interaction returns to View.
        app=slicer.app.applicationLogic()
        sel=app.GetSelectionNode()
        inter=app.GetInteractionNode()
        require(sel and inter and node.GetScene()==slicer.mrmlScene,
                "Нет активной сцены для разметки.")
        slicer.modules.markups.logic().SetActiveList(node)
        if sel.GetActivePlaceNodeClassName()!=node.GetClassName():
            sel.SetReferenceActivePlaceNodeClassName(node.GetClassName())
        if sel.GetActivePlaceNodeID()!=node.GetID():
            sel.SetReferenceActivePlaceNodeID(node.GetID())
        if multiple:
            inter.SwitchToPersistentPlaceMode()
        else:
            inter.SwitchToSinglePlaceMode()
        if (sel.GetActivePlaceNodeClassName()!=node.GetClassName() or
                sel.GetActivePlaceNodeID()!=node.GetID() or
                inter.GetCurrentInteractionMode()!=inter.Place):
            self.stop()
            raise ValueError("Slicer переключил инструмент. Нажмите стрелку и заново выберите линию или контур в мастере.")

    def reset_pen(self):
        self.penclock.stop()
        self.pending=[]
        self.pendingRedo=[]
        self.drag=None
        self.selectedHandles=[]

    def switch(self,i):
        self.alive()
        self.no_pending()
        self.pull_live()
        self.poll()
        self.stop()
        if i>0:
            for k,t in LINE_NAMES.items():
                require(len(self.state['lines'][k])==2,"На вкладке «Линии» поставьте две точки. "+t)
            axes(self.state)
            self.set_geometry()
        if i==2:
            self.cache={}
            self.remove_preview()
            self.result=report(self.state,self.data,self.A,self.region())
            self.show_results()
        else:
            if self.layer=='BV':
                self.layer=self.editlayer
                self.visible['BV']=False
            self.hide_output()
            if self.page!=1 or i!=1:self.cache={}
            self.result=None
        if i!=1:self.hide_live()
        self.view(i)
        self.paint_lines()
        if i==1:self.choose_layer(self.layer)
        if i==0:self.msg("Выберите линию. Её точки можно двигать на КТ в Slicer.")
        if i==2:
            self.mode('BV')
            self.jump(self.start_index())
            self.msg("Расчётная мозоль включает остаток BV после вычитания кортикала и слоя «Неясно».")

    def region(self):
        if 'region' not in self.cache:self.cache['region']=outer(self.state,self.A,self.data.shape)
        return self.cache['region']

    def scopes(self):
        if 'plan' not in self.cache:
            box,base,c,B=self.region()
            plan=native_plan(self.A,c,view_basis(self.state),base,[x.start for x in box][::-1])
            self.cache['plan']=plan
        return self.cache['plan']

    def controls_for(self,k):
        if 'display' not in self.cache:
            box,parts,_=measure(self.state,self.data,self.A,self.region(),preview=True) if self.page!=2 or not self.result else self.result[:3]
            self.cache['display']={t:embed(x,box,self.data.shape) for t,x in parts.items() if t in COL or t=='CallusBV'}
        ref=self.cache['display']
        if k in ('AutoCallusBV','CallusBV') and k not in ref:
            box=self.region()[0]
            raw={key:self.controls_for(key)[box] for key in CAL_RAW}
            classified=tissue_masks(ref['BV'][box],raw)
            for name in ('CallusBV','AutoCallusBV'):
                ref[name]=embed(classified[name],box,self.data.shape)
        if k not in ref:ref[k]=expand(self.state['raw'][k],self.data.shape)&ref['ROI']
        return ref[k]

    def native_layer(self,k):
        return plane(self.controls_for(k),self.dim,self.k)

    def fold(self):
        if self.compact or self.layer!='ROI':
            self.compact=not self.compact
            self.view(self.page)
            if not self.compact:self.msg("Оба окна доступны для разметки. Shift + щелчок совмещает срезы.")
            if self.compact:
                self.only.setChecked(False)
                self.visible[self.layer]=True
                if self.tool=='Точки' and self.layer!='ROI':self.choose_tool('Кисть')
                self.arm()
                self.msg(f"В Slicer выбрано RCT20 {self.animal} | Edit. Чтобы вернуть снимки, нажмите «Два среза».")
            else:self.draw()
        else:self.msg("Для правки границы оставьте открытым поперечный срез.")

    def book(self,s,d):
        # Manual/filled slice numbers are specific to their direction.
        old=s.get('orientation')
        if old==d:return
        banks=s.setdefault('books',{})
        if old is not None:banks[str(old)]={a:s[a] for a in ('manual','auto')}
        saved=banks.pop(str(d),{})
        for a in ('manual','auto'):s[a]=saved.get(a,{k:[] for k in CAL_RAW})
        s['orientation']=int(d)

    def protect(self,s,k,changes):
        # A perpendicular stroke can intersect a previously interpolated slice.
        for d,coords in changes.items():
            b=s if d==s.get('orientation') else s.get('books',{}).get(str(d))
            if b is None:continue
            crossed=set(map(int,coords))&set(b['auto'][k])
            if crossed:
                b['manual'][k]=sorted(set(b['manual'][k])|crossed)
                b['auto'][k]=sorted(set(b['auto'][k])-crossed)

    def set_geometry(self):
        c,B=axes(self.state)
        key=(tuple(c),tuple(B[:,2]),tuple(bone_axis(self.state)),roi_id(self.state))
        if self.cross is not None and self.baseSignature==key:return
        self.baseSignature=key
        self.inv=np.linalg.inv(self.A)
        self.sizes=np.array(self.data.shape[::-1],int)
        self.origin=world(c,self.inv)
        self.vox=np.linalg.norm(self.A[:3,:3],axis=0)
        self.cross=np.clip(np.rint(self.origin),0,self.sizes-1).astype(int)
        self.centers=[self.origin.copy(),self.origin.copy()]
        self.fastImage={}
        self.ax=self.A[:3,:3]/self.vox
        self.trans=int(np.argmax(np.abs(self.ax.T@bone_axis(self.state))))
        # Choose a one-to-one mapping between native voxels and screen axes.
        perm=max(itertools.permutations(range(3)),key=lambda p:sum(abs(self.ax[i,d]) for i,d in enumerate(p)))
        self.viewNames={}
        self.ori={}
        self.tints={}
        self.planes={}
        def basis(i):
            return self.ax[:,perm[i]]*(1 if self.ax[i,perm[i]]>=0 else -1)
        for name,order,signs,colour in [
                ('Red',(0,1,2),(-1,1,1),'#ff6551'),('Green',(0,2,1),(-1,1,1),'#85d853'),
                ('Yellow',(1,2,0),(-1,1,-1),'#ffe64c')]:
            d=perm[order[-1]]
            self.viewNames[d]=name
            self.planes[name]=d
            self.tints[d]=colour
            self.ori[d]=np.column_stack([sg*basis(i) for i,sg in zip(order,signs)])
        shaft=unit(np.diff(np.asarray(self.state['lines']['screw1']),axis=0)[0])
        self.alternates=sorted((d for d in range(3) if d!=self.trans),key=lambda d:abs(self.ax[:,d]@shaft))
        self.first=self.trans
        self.long=self.planes['Yellow'] if self.viewNames[self.first]=='Red' else self.alternates[0]
        self.pane=0
        self.anchorBounds=self.anchor_range(c,B[:,2])
        self.snapView={}
        self.write_views(True)

    def anchor_range(self,c,v):
        # Continue past the adjustable slab along its normal.
        t=self.inv[:3,:3]@v
        p=world(c,self.inv)
        ends=[sorted((-a/b,(n-1-a)/b)) for a,b,n in zip(p,t,self.sizes) if abs(b)>1e-8]
        mid=last_plane(self.state)//2
        rate=mid/half_width(self.state)
        return min(0,int(np.ceil(max(x[0] for x in ends)*rate))+mid),max(2*mid,int(np.floor(min(x[1] for x in ends)*rate))+mid)

    def in_roi(self,d):
        if d==self.trans:return [p['index'] for p in self.scopes()['slices']]
        key=('ids',d)
        if key not in self.cache:
            box,r,c,B=self.region()
            ix=np.flatnonzero(r.any(axis=tuple(a for a in range(3) if a!=2-d)))+box[2-d].start
            self.cache[key]=list(map(int,ix))
        return self.cache[key]

    def start_index(self):
        return int(self.cross[(self.first,self.long)[self.pane]])

    def use(self,pane):
        self.drawPane=pane
        self.board=self.boards[pane]
        self.dim=(self.first,self.long)[pane]
        self.k=int(self.cross[self.dim])
        self.nativeIndex=self.k
        self.transform()

    def select_pane(self,i,redraw=True):
        if self.page<1 or self.drag:return
        if self.oblique() and i:
            self.msg("Справа виден уровень контура. Для правки тканей в обеих плоскостях выберите слой тканей.")
            return
        if i!=self.pane:self.no_pending()
        self.pane=i
        self.use(i)
        self.sliders()
        if redraw:self.draw()

    def pane_press(self,i):
        if self.oblique() and i:return
        self.select_pane(i,False)
        self.press()
        if not self.drag:self.draw()

    def pane_release(self,i):
        if self.pane==i:self.release()

    def finish_pane(self,i):
        if self.pane==i:self.complete()

    def oblique(self):
        # Keep metric ROI handles on their defining plane at every window size.
        return self.layer=='ROI'

    def change_side(self,side):
        self.side=int(side)
        for frame,board in zip(self.panels,self.boards):
            frame.setFixedSize(self.side,self.side)
            board.setFixedSize(self.side,self.side)
            board.setIconSize(qt.QSize(self.side,self.side))
        self.right.setFixedWidth(self.side*2+10)
        if self.topOn:self.tight_toolbar(self.right.width)
        for i,picks in enumerate(self.pickers):
            for name,b in picks.items():
                title={'Red':'Красный','Yellow':'Жёлтый','Green':'Зелёный'}[name]
                b.setText(title if self.side>=444 else {'Red':'Крас.','Yellow':'Жёлт.','Green':'Зел.'}[name])
            self.zooms[i].setFixedWidth(62 if self.side<444 else 72)
            self.zoomOut[i].setFixedWidth(24 if self.side<444 else 30)
            self.zoomIn[i].setFixedWidth(24 if self.side<444 else 30)
        self.fastImage.clear()

    def field_width(self,i):
        span=30.
        if self.oblique() and i==1:span=max(span,3.6*half_width(self.state))
        return span/self.factors[self.zooms[i].currentIndex]

    def zoom_changed(self,i):
        if self.page<1 or self.cross is None:return
        if not self.oblique():self.centers[i]=self.cross.astype(float)
        self.zoomOut[i].setEnabled(self.zooms[i].currentIndex>0)
        self.zoomIn[i].setEnabled(self.zooms[i].currentIndex<len(self.factors)-1)
        self.draw()

    def zoom_step(self,i,step):
        if self.drag:return
        z=self.zooms[i]
        z.setCurrentIndex(int(np.clip(z.currentIndex+step,0,len(self.factors)-1)))
        self.zoom_changed(i)

    def toggle_large(self):
        if self.page not in (1,2) or self.compact or self.drag:return
        # Always open the working editor from the read-only result tab too.
        if self.page==2:
            if self.editlayer=='ROI':self.editlayer='Cortex'
            self.switch(1)
        self.large=not self.large
        if not self.large:self.solo=None
        self.esc.setEnabled(self.large)
        self.bigBtn.setText("Назад · Esc" if self.large else "Крупно")
        if self.large:
            self.layout_size()
            self.win.showFullScreen()
        else:
            self.win.showNormal()
            self.layout_size()
        self.win.activateWindow()
        self.set_options()
        self.use(self.pane)
        self.sliders()
        self.draw()

    def one_view(self,i):
        if self.page<1 or self.oblique() or self.drag:return
        if self.page==2:
            if self.editlayer=='ROI':self.editlayer='Cortex'
            self.switch(1)
        self.select_pane(i,False)
        self.solo=i if self.solo is None else None
        if not self.large:
            self.toggle_large()
        else:
            self.layout_size()
            self.draw()

    def focus_native(self,d):
        # If the user navigates from Slicer, reuse whichever pane already shows d.
        if self.first==d:self.pane=0
        elif self.long==d:self.pane=1
        elif d==self.trans:
            self.first=d
            self.pane=0
        else:
            self.long=d
            self.pane=1

    def choose_view(self,i,name):
        if self.page<1 or self.drag or self.oblique():return
        self.no_pending()
        pair=[self.first,self.long]
        d=self.planes[name]
        if pair[1-i]==d:pair[1-i]=pair[i]
        pair[i]=d
        self.first,self.long=pair
        self.select_pane(i)

    def other_plane(self):
        if not self.oblique():
            d=next(i for i in range(3) if i not in (self.first,self.long))
            self.choose_view(1,self.viewNames[d])

    def update_choices(self):
        if not hasattr(self,'first') or self.page<1:return
        for i,d in enumerate((self.first,self.long)):
            for name,b in self.pickers[i].items():
                b.setVisible(not self.oblique())
                b.setChecked(name==self.viewNames[d])
            self.titles[i].setVisible(self.oblique())
            self.numbers[i].setVisible(not self.oblique())

    def draw_slab_guides(self,stroke,path):
        # Intersections of the actual slab with native sections, including
        # preview before either outer contour has been drawn.
        c,B=axes(self.state)
        n=B[:,2]
        r=np.array([self.X@n,self.Y@n])
        if np.linalg.norm(r)<1.e-8:return
        v=unit(np.array([-r[1],r[0]]))*self.side*2
        for z,colour in ((-half_width(self.state),COL['ROI']),(half_width(self.state),COL['ROI']),
                         (self.roi_z(),'#ffde55')):
            p=self.mid+(z-(self.centre-c)@n)*r/(r@r)
            stroke(colour,1.35)
            path(np.stack([p-v,p+v]),False)

    def home_roi(self):
        self.no_pending()
        self.cross=np.clip(np.rint(self.origin),0,self.sizes-1).astype(int)
        self.centers=[self.origin.copy(),self.origin.copy()]
        self.write_views(True)
        self.pane=0
        self.jump(last_plane(self.state)//2 if self.oblique() else self.start_index())

    def aim(self,xy,draw=True):
        self.no_pending()
        if self.oblique():return
        others=[i for i in range(3) if i!=self.dim]
        self.cross[others]=np.clip(np.rint(self.model(xy)),0,self.sizes[others]-1).astype(int)
        if draw:self.centers=[self.cross.astype(float),self.cross.astype(float)]
        self.write_views()
        if draw:self.draw()

    def wheel(self,i,n):
        if not n:return
        bar=self.scrollers[i]
        bar.blockSignals(True)
        bar.setValue(0)
        bar.blockSignals(False)
        if self.ready:self.safe(lambda:self.step(i,1 if n>0 else -1))

    def step(self,i,t):
        if self.drag or self.page<1:return
        self.no_pending()
        if not self.oblique():self.select_pane(i,False)
        self.navigate(t)

    def next_layer(self):
        k={'ROI':'Metal','Metal':'Cortex'}.get(self.layer)
        if k:self.choose_layer(k)
        else:self.switch(2)

    def choose_layer(self,k):
        self.no_pending()
        if k=='ROI':
            self.stop()
            self.hide_live()
            self.pane=0
            if self.compact:self.fold()
        if k!='ROI':
            self.set_geometry()
            self.scopes()
            self.controls_for('ROI')
        self.mode(k)
        self.jump(self.index if k=='ROI' else self.start_index())
        if k!='ROI':self.arm()
        if k=='ROI':
            if roi_ready(self.state):
                self.msg("Границы ROI заданы. Можно править точки, заполнить промежутки или перейти к металлу.")
            else:self.msg("Обведите два крайних среза. Добавьте срезы по форме кости. Заполнение можно отменить.")
        elif k=='Metal':self.msg("Металл выделен автоматически внутри ROI. При необходимости подправьте кистью или ластиком.")
        elif k=='Cortex':self.msg("Обведите кортикал. Остаток BV автоматически относится к мозоли. Неясные участки можно отметить отдельно.")
        elif k=='CallusROI':self.msg("Контур мозоли необязателен. Он сохраняет источник метки. Для исключения из мозоли выберите «Кортикал» или «Неясно».")
        else:self.msg("Отметьте участки, которые трудно отнести к кости или мозоли.")

    def mode(self,k):
        self.layer=k
        if k!='BV':self.editlayer=k
        if k=='Metal':
            for key in CAL_RAW:self.visible[key]=True
            self.visible.update(Guard=True,ROI=True)
        elif k in (*CAL_RAW,'BV'):
            for key in CAL_RAW:self.visible[key]=True
            self.visible['Metal']=True
            self.visible['ROI']=True
        if k!='Metal':self.remove_preview()
        self.only.setChecked(False)
        self.visible[k]=True
        self.visible['AutoCallusBV']=k not in ('ROI','Metal') and self.editMissing
        if k=='BV':self.visible['BV']=False
        self.tool='Точки' if k=='ROI' else 'Кисть'
        if k not in ('ROI','BV'):self.state['lastLayer']=k
        self.reset_pen()
        self.sync_controls()
        self.set_options()

    def sliders(self):
        a,b=self.anchorBounds if self.oblique() else (0,int(self.sizes[self.dim]-1))
        val=self.index if self.oblique() else self.k
        for sl in (self.slider,self.resultSlider):
            sl.blockSignals(True)
            backwards=not self.oblique() and self.dim==self.trans and self.ax[:,self.dim]@bone_axis(self.state)<0
            sl.setInvertedAppearance(bool(backwards))
            sl.setInvertedControls(bool(backwards))
            sl.setRange(a,b)
            sl.setValue(val)
            sl.blockSignals(False)

    def jump(self,idx):
        if self.drag:return
        self.no_pending()
        self.reset_pen()
        if self.oblique():
            self.pane=0
            self.index=int(np.clip(idx,*self.anchorBounds))
            c,B=axes(self.state)
            xyz=c+self.roi_z()*B[:,2]
            self.cross=np.clip(np.rint(world(xyz,self.inv)),0,self.sizes-1).astype(int)
        else:
            d=(self.first,self.long)[self.pane]
            self.cross[d]=int(np.clip(idx,0,self.sizes[d]-1))
        self.use(self.pane)
        self.sliders()
        self.write_views()
        self.sync_controls()
        self.draw()

    def navigate(self,t):
        if self.oblique():self.jump(self.index+t)
        else:
            # Follow the v1.8 bone direction on the transverse pane.
            s=1
            if self.dim==self.trans and self.ax[:,self.dim]@bone_axis(self.state)<0:s=-1
            self.jump(self.k+s*t)

    def only_ct(self):
        self.draw()
        self.arm()

    def set_options(self):
        names=dict(TITLES,Guard="Отступ винтов",BV="Кость BV",AutoCallusBV="Автодобавка · жёлтый")
        names['CallusROI']='Мозоль по контуру' if self.layer=='CallusROI' else 'Расчётная мозоль'
        self.showList.clear()
        self.showList.addItem("Слои…")
        self.optKeys=[k for k in COL if k!='AutoCallusBV' or self.page==2 or (self.page==1 and self.layer!='ROI')]
        for key in self.optKeys:self.showList.addItem(("✓  " if self.visible[key] else "     ")+names[key])
        if self.page==1 and self.layer in CAL_RAW:
            self.showList.addItem("Начать слой заново…")
        self.showList.setCurrentIndex(0)
        self.showList.setToolTip("Выбирайте строку, чтобы скрыть или показать слой")

    def toggle_missing(self):
        if self.page!=1 or self.layer=='ROI':return
        self.editMissing=bool(self.showMissing.checked)
        self.visible['AutoCallusBV']=self.editMissing
        self.only.setChecked(False)
        self.set_options()
        self.draw()
        self.arm()

    def toggle_overlay(self,i):
        if i>len(self.optKeys):
            self.set_options()
            self.no_pending()
            k=self.layer
            if k not in CAL_RAW or self.page!=1:return
            if not slicer.util.confirmYesNoDisplay("Очистить слой «"+TITLES[k]+"» в текущей ROI на всех срезах? Остальные слои и сохранённые файлы останутся без изменений. Можно отменить одной кнопкой.",windowTitle='Начать слой заново',parent=self.win):return
            self.new_layer()
            return
        if i>0:
            k=self.optKeys[i-1]
            self.visible[k]=not self.visible[k]
            if k=='AutoCallusBV' and self.page==1:self.editMissing=self.visible[k]
            self.only.setChecked(False)
        self.set_options()
        self.draw()
        self.arm()

    def new_layer(self):
        k=self.layer
        require(k in CAL_RAW and self.page==1,"Выберите слой тканей.")
        s=copy.deepcopy(self.state)
        mask=expand(s['raw'][k],self.data.shape)
        mask[self.controls_for('ROI')]=False
        s['raw'][k]=nonempty(mask)
        for bank in [s.get('erased',{}),*s.get('generated',{}).values()]:
            if k in bank:
                ids=np.asarray(bank[k],np.int32)
                bank[k]=ids[~self.controls_for('ROI').ravel()[ids]]
        s['auto'][k]=[]
        s['manual'][k]=[]
        for bank in s.get('books',{}).values():
            for prop in ['manual','auto']:bank[prop][k]=[]
        self.commit(s,"Очистка слоя • "+TITLES[k])
        self.mode(k)
        self.draw()
        self.msg("Обведите слой на нескольких срезах и нажмите «Заполнить между срезами».")

    def choose_tool(self,t):
        self.no_pending()
        self.tool=t
        if t=='Точки' and self.compact:self.fold()
        self.only.setChecked(False)
        self.visible[self.layer]=True
        self.set_options()
        self.sync_controls()
        self.draw()
        self.arm()

    def help_text(self):
        roi=self.oblique()
        self.update_choices()
        self.titles[1].setEnabled(not roi)
        for button in self.expandButtons:button.setVisible(not roi)
        for i,b in enumerate(self.titles):b.setChecked(i==self.pane)
        if roi:
            z=self.roi_z()
            on=0<=self.index<=last_plane(self.state)
            tp=('ручной' if self.index in self.state['roi'] else 'пустой') if on else 'только просмотр'
            if self.index in self.state['autoR']:tp='заполнен'
            self.loc.setText(f"{z:+g} мм    ·    {tp}")
            self.titles[0].setText(f"Срез ROI    {z:+g} мм")
            self.titles[1].setText("Вдоль  ·  положение среза")
            self.titles[1].setToolTip("При правке наружного контура здесь показан уровень среза. Для тканей доступны обе плоскости.")
            self.caption.setText(slab_name(self.state)+"    ·    Зелёные границы ROI, жёлтый срез, красная линия перелома.")
            self.guide.setText(f"Ручных срезов — {len(self.state['roi'])-len(self.state['autoR'])}, заполненных — {len(self.state['autoR'])}. Шаг {mmstr(half_width(self.state)*2/last_plane(self.state))} мм.")
            self.editHelp.setText("Обведите границу слева. Правый щелчок замыкает контур. Shift + щелчок удаляет точку.")
            return
        rn={'Red':'красный','Yellow':'жёлтый','Green':'зелёный'}
        for i,d in enumerate((self.first,self.long)):
            k=int(self.cross[d])
            title=('Поперёк' if d==self.trans else 'Вдоль')+' · '+rn[self.viewNames[d]]
            suffix="   ·   активный" if i==self.pane else ""
            self.numbers[i].setText(f"{title}   {k+1} / {self.sizes[d]}"+suffix)
            self.numbers[i].setToolTip(f"Индекс {'IJK'[d]} = {k}. Кнопки рядом листают этот вид.")

        ids=self.in_roi(self.dim)

        n=self.k
        tag=(f"ROI {ids.index(n)+1}/{len(ids)}" if n in ids else 'вне ROI · просмотр')
        if self.layer=='Metal':tag+=f" · металл {count(self.native_layer('Metal'))}"
        self.loc.setText(f"КТ {n+1}/{self.sizes[self.dim]}  ·  {tag}")
        left=self.in_roi(self.trans)
        u=int(self.cross[self.trans])
        ix=(f"ROI {left.index(u)+1}/{len(left)}" if u in left else "Вне ROI")
        if self.page==1 and self.layer!='ROI':self.review_status()
        coat='мозоль по контуру' if self.layer=='CallusROI' else 'расчётная мозоль'
        text=f"Кортикал — синий   ·   {coat} — оранжевый   ·   неясно — лиловый"
        if self.visible['AutoCallusBV']:text+="   ·   жёлтая часть уже в мозоли"
        elif self.layer=='Metal':text+="   ·   металл — красный   ·   отступ винтов — розовый"
        if self.first!=self.trans and self.long!=self.trans:ix=slab_name(self.state)
        self.caption.setText(('Только КТ  ·  ' if self.only.checked else '')+ix+'    |    '+text)
        self.caption.setToolTip(self.caption.text)
        self.loc.setToolTip(slab_name(self.state))
        self.guide.setText("Колесо или ‹ › листают каждое окно. Shift + щелчок совмещает срезы. За пределами ROI доступен просмотр.")
        self.editHelp.setText("Обведите участок в любом окне. Правый щелчок замыкает контур. Точки можно тянуть." if self.tool=='Точки' else
                              "Один слой в обоих окнах и в Slicer. Повторные мазки объединяются.")
        if self.page==1 and self.layer in CAL_RAW and self.tool!='Точки':
            if self.layer=='Uncertain' and self.tool=='Ластик':
                self.editHelp.setText("Сотрите лиловую метку. Затем выберите «Кортикал» или «Мозоль» на том же срезе.")
            elif self.tool=='Ластик':
                self.editHelp.setText("Ластик снимает выбранную метку. Остаток BV возвращается в расчётную мозоль.")
            elif self.layer=='Uncertain' and not self.only.checked:
                self.editHelp.setText("Кисть ставит лиловую метку «Неясно». Если ткань узнаваема, выберите «Кортикал» или «Мозоль».")
            elif self.visible['AutoCallusBV'] and not self.only.checked:
                self.editHelp.setText("Жёлтый контур входит в расчётную мозоль. Отметьте кортикал или неясные участки.")

    def transform(self):
        c,B=axes(self.state)
        self.scale=self.field_width(self.drawPane)/(self.side-1)
        self.mid=(self.side-1)*.5
        if self.oblique():
            self.centre=c+self.roi_z()*B[:,2]
            self.X=B[:,0]*self.scale
            self.Y=-B[:,1]*self.scale
            self.o=np.zeros(2)
            self.M=np.diag([self.scale,-self.scale])
        else:
            basis=self.ori[self.dim]
            p=self.centers[self.drawPane].copy()
            p[self.dim]=self.k
            self.centre=world(p,self.A)
            self.X=basis[:,0]*self.scale
            self.Y=-basis[:,1]*self.scale
            other=[i for i in range(3) if i!=self.dim]
            self.o=p[other]
            self.M=(np.vstack([self.X,self.Y])@self.inv[:3,:3].T)[:,other]
        self.invM=np.linalg.inv(self.M)

    def canvas(self,points):
        return (np.asarray(points)-self.o)@self.invM+self.mid

    def model(self,point):
        return (np.asarray(point)-self.mid)@self.M+self.o

    def back(self):
        # Linear display of intensities only. Classifications remain on the native grid.
        key=(tuple(self.centre),tuple(self.X),tuple(self.Y),self.window.currentIndex)
        if key in self.fastImage:return self.fastImage[key]
        width=self.side
        hi,lo=((2500,0),(5000,0),(1400,-250))[self.window.currentIndex]
        x=(np.arange(width)-self.mid)
        inv=np.linalg.inv(self.A)
        start=world(self.centre,inv)
        dx=inv[:3,:3]@self.X
        dy=inv[:3,:3]@self.Y
        grid=(start[:,None,None]+dx[:,None,None]*x[None,None,:]+dy[:,None,None]*x[None,:,None])[::-1]
        cut=ndi.map_coordinates(self.data,grid,order=1,output=np.float32,mode='constant',cval=lo)
        img=np.clip((cut-lo)*(255./(hi-lo)),0,255).astype('u1')
        if len(self.fastImage)>10:self.fastImage.clear()
        self.fastImage[key]=img
        return img

    def contours(self,k):
        if k=='ROI' and self.oblique():
            return [self.state['roi'][self.index]] if self.index in self.state['roi'] else []
        key=('paths',self.dim,self.k,k)
        if key not in self.cache:
            mask=self.native_layer(k)
            pp=rings(mask)
            if k in ('Metal',*CAL_RAW) and pp:
                opt=[simplify(p) for p in pp]
                pp=[q if np.array_equal(raster(q,mask.shape),raster(p,mask.shape)) else p for p,q in zip(pp,opt)]
            self.cache[key]=pp
        return self.cache[key]

    def cross_lines(self,pen,stroke,path):
        other=[d for d in range(3) if d!=self.dim]
        pos=self.canvas(self.cross[other])
        pen.setBrush(qt.QBrush(qt.Qt.NoBrush))
        for j,d in enumerate(other):
            u=int(np.argmax(np.abs(self.invM[j])))
            t=pos[u]
            if t<0 or t>=self.side:continue
            # Interrupted hairlines keep the central pixels visible.
            pen.setOpacity(.60 if d in (self.first,self.long) else .32)
            stroke(self.tints[d],1.)
            for lo,hi in [(0,pos[1-u]-7),(pos[1-u]+7,self.side-1)]:
                if hi>lo:
                    v=np.array([[t,lo],[t,hi]])
                    path(v if u==0 else v[:,::-1],False)
        pen.setOpacity(1.)

    def draw(self):
        if self.page<1 or self.cross is None:return
        if self.solo is not None and (self.solo!=self.pane or self.oblique()):
            self.solo=None if self.oblique() else self.pane
            self.layout_size()
        if self.page==1 and self.layer!='ROI':
            self.push_live()
        if self.page==2:self.result_visibility()
        if not self.oblique():
            for i,center in enumerate(self.centers):
                follow=np.abs(center-self.cross)*self.vox>self.field_width(i)*.46
                if not self.pending and not self.drag:center[follow]=self.cross[follow]
        self.use(self.pane)
        self.help_text()
        self.toolbar_state()
        if self.compact:return
        self.paint_plane(True)
        if self.solo is not None:return
        if self.oblique():
            self.roi_reference()
            self.use(0)
            return
        try:
            self.use(1-self.pane)
            self.paint_plane(False)
        finally:self.use(self.pane)

    def roi_reference(self):
        # Both views use physical RAS coordinates. On the right keep the bone
        # vertical so the actual tilt of a fracture-based slab remains visible.
        s=self.state
        c,B=axes(s)
        n=B[:,2]
        shaft=bone_axis(s)
        ends=np.asarray(s['lines']['fracture'],float)
        f=unit(ends[1]-ends[0])
        v=f-shaft*(f@shaft)
        if np.linalg.norm(v)<1e-6:v=B[:,0]-shaft*(B[:,0]@shaft)
        v=unit(v)
        if v@B[:,0]<0:v=-v
        tangent=v
        # For a nearly axial fracture, use the actual in-plane trace.
        if orient_mode(s)=='fracture':
            tangent=f if f@v>=0 else -f
        size=self.field_width(1)/(self.side-1)
        self.centre=c
        self.X=v*size
        self.Y=-shaft*size
        im=self.back()
        pix=qt.QPixmap()
        if not pix.loadFromData(('P5\n%d %d\n255\n'%(self.side,self.side)).encode()+im.tobytes()):return
        painter=qt.QPainter(pix)
        try:
            painter.setRenderHint(qt.QPainter.Antialiasing,True)
            def xy(point):
                return np.rint([self.mid+(point@v)/size,self.mid-(point@shaft)/size]).astype(int)
            def segment(a,b,col,w=1.3):
                pen=qt.QPen(qt.QColor(col))
                pen.setWidthF(float(w))
                painter.setPen(pen)
                x,y=xy(a)
                u,t=xy(b)
                painter.drawLine(int(x),int(y),int(u),int(t))
            def guide(d,col,w=1.3):
                z=n*d
                l=tangent*size*self.side*1.6
                segment(z-l,z+l,col,w)
            trace=B[:,:2].T@tangent
            normal=np.array([-trace[1],trace[0]])
            for i,poly in s['roi'].items():
                xs=[]
                uv=np.column_stack([poly@trace,poly@normal])
                for a,b in zip(uv,np.roll(uv,1,axis=0)):
                    if (a[1]<=0)!=(b[1]<=0):xs.append(a[0]-a[1]*(b[0]-a[0])/(b[1]-a[1]))
                xs.sort()
                z=level_mm(s,i)*n
                for x,y in zip(xs[::2],xs[1::2]):
                    segment(z+tangent*x,z+tangent*y,'#16885e',.9)
            for d in (-half_width(s),half_width(s)):guide(d,COL['ROI'],1.8)
            guide(self.roi_z(),'#ffde55')
            segment(ends[0]-c,ends[1]-c,'#ff6166',1.8)
        finally:painter.end()
        self.boards[1].setIcon(qt.QIcon(pix))

    def stroke_preview(self,key):
        # Read the line common to the active brush plane and the other plane.
        # Present it immediately in the second view without committing half a stroke.
        d=(self.first,self.long)[self.pane]
        k=self.dim
        short=self.native_layer(key).copy()
        src=self.drag[1]
        cut0=[slice(None)]*2
        cut1=[slice(None)]*2
        cut0[[i for i in (2,1,0) if i!=k].index(d)]=int(self.cross[d])
        cut1[[i for i in (2,1,0) if i!=d].index(k)]=int(self.cross[k])
        short[tuple(cut0)]=src[tuple(cut1)]
        return short

    def paint_plane(self,focused):

        im=self.back()
        pix=qt.QPixmap()
        require(pix.loadFromData(('P5\n%d %d\n255\n'%(self.side,self.side)).encode()+im.tobytes()),"Не удалось показать срез.")
        pen=qt.QPainter(pix)
        try:
            pen.setRenderHint(qt.QPainter.Antialiasing,True)
            def stroke(hexcode,width):
                p=qt.QPen(qt.QColor(hexcode))
                p.setWidthF(float(width))
                pen.setPen(p)
            def path(v,closed=True):
                if len(v)<2:return
                q=qt.QPainterPath()
                q.moveTo(float(v[0,0]),float(v[0,1]))
                for x,y in v[1:]:q.lineTo(float(x),float(y))
                if closed:q.closeSubpath()
                pen.drawPath(q)
            def dot(pt,r,clr):
                x,y=map(int,np.rint(pt))
                pen.setBrush(qt.QBrush(qt.QColor(clr)))
                pen.drawEllipse(x-r,y-r,2*r,2*r)
            if not self.only.checked:
                if self.oblique():keys=['ROI']
                elif self.page==2:keys=['ROI','Guard','Metal','BV','CallusBV','Cortex','Uncertain','AutoCallusBV']
                else:
                    # Show the residual as one contour. Only explicit editing of the
                    # optional CallusROI layer exposes its original manual handles.
                    keys=[k for k in COL if k not in (self.layer,'AutoCallusBV')]+[self.layer,'AutoCallusBV']
                    if self.layer!='CallusROI':
                        keys=['CallusBV' if k=='CallusROI' else k for k in keys]
                for k in keys:
                    if not self.visible.get('CallusROI' if k=='CallusBV' else k,False):continue
                    colour=COL['CallusROI' if k=='CallusBV' else k]
                    active=k==self.layer and self.page==1
                    paths=self.contours(k)
                    if self.drag and self.drag[0]=='paint' and (active or (k in ('AutoCallusBV','CallusBV') and self.layer in CAL_RAW)):
                        painted=self.drag[1] if focused else self.stroke_preview(self.layer)
                        if k in ('AutoCallusBV','CallusBV'):
                            # During the stroke preview only the two visible slices.
                            # Full volumes and statistics change on release, never mid-stroke.
                            masks={key:painted if key==self.layer else self.native_layer(key) for key in CAL_RAW}
                            paths=rings(tissue_masks(self.native_layer('BV'),masks)[k])
                        elif not focused:paths=rings(painted)
                    if active and self.drag and focused:
                        if self.drag[0]=='point':paths=self.drag[1]
                        elif self.drag[0]=='paint':paths=rings(self.drag[1])
                    if (active or k=='CallusBV') and k!='ROI' and paths and not (self.drag and self.drag[0]=='point'):
                        area=qt.QPainterPath()
                        area.setFillRule(qt.Qt.OddEvenFill)
                        for loop in paths:
                            vv=self.canvas(loop)
                            if len(vv)<3:continue
                            area.moveTo(float(vv[0,0]),float(vv[0,1]))
                            for x,y in vv[1:]:area.lineTo(float(x),float(y))
                            area.closeSubpath()
                        tint=qt.QColor(colour)
                        tint.setAlpha(29 if k=='CallusBV' else 39)
                        pen.fillPath(area,qt.QBrush(tint))
                    for j,p in enumerate(paths):
                        v=self.canvas(p)
                        pen.setBrush(qt.QBrush(qt.Qt.NoBrush))
                        stroke(colour,1.9 if active else 1.35)
                        path(v)
                        if active and self.tool=='Точки' and not self.pending and focused:
                            stroke('#103238',.9)
                            for t,pt in enumerate(v):dot(pt,3 if len(v)<85 else 2,colour)
                            for t in self.selectedHandles:
                                if t<len(v):
                                    stroke("#ff3072",2.5)
                                    pen.setBrush(qt.QBrush(qt.Qt.NoBrush))
                                    x,y=map(int,np.rint(v[t]))
                                    pen.drawEllipse(x-9,y-9,18,18)
                if focused and self.pending:
                    v=self.canvas(self.pending)
                    stroke('#ffe388',2)
                    pen.setBrush(qt.QBrush(qt.Qt.NoBrush))
                    path(v,False)
                    for j,pt in enumerate(v):
                        dot(pt,4 if j==0 else 2,'#ffb33f')
                        if j in self.selectedHandles:
                            stroke('#ff397c',2.4)
                            pen.setBrush(qt.QBrush(qt.Qt.NoBrush))
                            x,y=map(int,np.rint(pt))
                            pen.drawEllipse(x-9,y-9,18,18)
                            stroke('#ffe388',2)
                if focused and self.drag and self.drag[0]=='paint':
                    x,y=map(int,self.drag[2])
                    r=max(2,int(self.radius.value*.5/self.scale))
                    stroke('#f6f7ed',1.25)
                    pen.setBrush(qt.QBrush(qt.Qt.NoBrush))
                    pen.drawEllipse(x-r,y-r,2*r,2*r)
                if not self.oblique():
                    self.cross_lines(pen,stroke,path)
        finally:pen.end()
        self.board.setIcon(qt.QIcon(pix))

    def cursor(self):
        p=self.board.mapFromGlobal(qt.QCursor.pos())
        return np.clip([p.x(),p.y()],0,self.side-1).astype(float)

    def press(self,xy=None):
        if self.layer!='ROI' and ((qt.QApplication.keyboardModifiers() & qt.Qt.ShiftModifier) or self.page==2):
            self.aim(self.cursor() if xy is None else xy)
            return
        if self.page!=1:return
        if self.layer=='ROI':require(0<=self.index<=last_plane(self.state),"За границей ROI доступен просмотр. Нажмите «К ROI».")
        else:require(self.native_layer("ROI").any(),"Здесь только просмотр. Нажмите «К ROI», чтобы вернуться к разметке.")
        require(not self.only.checked and self.visible[self.layer],"В режиме просмотра нажмите «Кисть» или «Точки», чтобы вернуться к разметке.")
        self.selectedHandles=[]
        self.pendingRedo=[]
        pos=self.cursor() if xy is None else np.asarray(xy,float)
        if self.layer!='ROI' and not self.pending:
            self.aim(pos,draw=False)
        if self.tool!='Точки':
            self.drag=['paint',self.native_layer(self.layer).copy(),pos]
            self.brush(pos)
            self.penclock.start()
            return
        if self.pending:
            if len(self.pending)>=3 and np.linalg.norm(self.canvas(self.pending[0])-pos)<9:
                self.complete()
                return
            distances=np.linalg.norm(self.canvas(self.pending)-pos,axis=1)
            if distances.min()<7:
                self.drag=['draft',int(distances.argmin()),pos.copy()]
                self.penclock.start()
                return
            self.pending.append(self.model(pos))
        else:
            pp=self.contours(self.layer)
            if pp:
                best=min((float(d.min()),j,int(d.argmin())) for j,p in enumerate(pp) for d in [np.linalg.norm(self.canvas(p)-pos,axis=1)])
                if best[0]<9:
                    if self.layer=='ROI' and qt.QApplication.keyboardModifiers() & qt.Qt.ShiftModifier:
                        require(len(pp[0])>3,"В замкнутом контуре должно остаться хотя бы три точки.")
                        self.apply_roi(np.delete(pp[0],best[2],axis=0))
                        self.draw()
                        return
                    self.drag=['point',copy.deepcopy(pp),best[1],best[2],pos.copy()]
                    self.penclock.start()
                    return
            if self.layer=='ROI' and pp:
                path=self.canvas(pp[0])
                edges=np.roll(path,-1,axis=0)-path
                u=np.clip(np.sum((pos-path)*edges,axis=1)/np.maximum(1.e-10,np.sum(edges**2,axis=1)),0,1)
                distances=np.linalg.norm(pos-path-u[:,None]*edges,axis=1)
                if distances.min()<7:
                    self.apply_roi(np.insert(pp[0],int(distances.argmin())+1,self.model(pos),axis=0))
                    self.draw()
                    return
                self.msg("Тяните зелёную точку. Для нового контура сначала нажмите «Очистить срез».")
                return
            self.pending=[self.model(pos)]
        self.draw()
        self.sync_controls()

    def brush(self,pos):
        mask=self.drag[1]
        prev=self.drag[2]
        r=self.radius.value*.5
        steps=max(1,int(np.ceil(np.linalg.norm(pos-prev)*self.scale/max(.04,r*.5))))
        pixels=np.linalg.norm(self.A[:3,:3],axis=0)[[j for j in range(3) if j!=self.dim]]
        for x,y in self.model(np.linspace(prev,pos,steps+1)):
            a,b=np.ceil(r/pixels).astype(int)+1
            r0,r1=max(0,int(y)-b),min(mask.shape[0],int(y)+b+1)
            c0,c1=max(0,int(x)-a),min(mask.shape[1],int(x)+a+1)
            if r0>=r1 or c0>=c1:continue
            u,v=np.ogrid[r0:r1,c0:c1]
            disk=((u-y)*pixels[1])**2+((v-x)*pixels[0])**2<=r*r
            if not disk.any():disk[np.clip(int(round(y))-r0,0,r1-r0-1),np.clip(int(round(x))-c0,0,c1-c0-1)]=True
            mask[r0:r1,c0:c1][disk]=self.tool=='Кисть'
        mask&=self.native_layer('ROI')
        self.drag[2]=pos
        self.draw()

    def motion(self,xy=None):
        if not self.drag:return
        pos=self.cursor() if xy is None else np.asarray(xy,float)
        d=self.drag
        if d[0]=='draft':
            if not np.array_equal(d[2],pos):
                self.pending[d[1]]=self.model(pos)
                d[2]=pos
                self.draw()
        elif d[0]=='paint':
            if not np.array_equal(d[2],pos):self.brush(pos)
        elif not np.array_equal(d[4],pos):
            d[1][d[2]][d[3]]=self.model(pos)
            d[4]=pos
            self.draw()

    def release(self,xy=None):
        self.penclock.stop()
        if not self.drag:return
        self.motion(xy)
        d=self.drag
        self.drag=None
        try:
            if d[0]=='draft':return
            if d[0]=='paint':self.apply_mask(d[1],self.tool)
            elif self.layer=='ROI':
                if not np.allclose(self.state['roi'][self.index],d[1][0]):self.apply_roi(d[1][0])
            else:
                target=merge_handles(self.native_layer(self.layer),self.contours(self.layer),d[1],d[2])
                self.apply_mask(target,'Правка точки')
        finally:self.draw()

    def complete(self):
        if self.page!=1 or not self.pending:return
        require(len(self.pending)>=3,"Поставьте хотя бы три точки.")
        p=np.asarray(self.pending,float)
        if self.layer=='ROI':self.apply_roi(p)
        else:
            check_polygon(p,TITLES[self.layer])
            self.apply_mask(self.native_layer(self.layer)|raster(p,self.native_layer(self.layer).shape),'Контур')
        self.reset_pen()
        self.draw()
        self.sync_controls()

    def apply_roi(self,p):
        check_polygon(p,f"ROI {self.roi_z():+g} мм")
        s=copy.deepcopy(self.state)
        s['roi'][self.index]=p.copy()
        s['autoR']=sorted(set(s['autoR'])-{self.index})
        s['islands'].pop(str(self.index),None)
        self.commit(s,f"Контур {self.roi_z():+g} мм")
        self.msg("Контур сохранён. Можно двигать точки или выбрать следующий срез.")

    def apply_mask(self,target,title,force=False):
        target=target&self.native_layer("ROI")
        if not force and np.array_equal(self.native_layer(self.layer),target):
            self.msg("Маска не изменилась. Повторные мазки одного слоя объединяются внутри ROI.")
            return
        s=copy.deepcopy(self.state)
        if self.layer!='Metal':
            self.book(s,self.dim)
            delta=np.flatnonzero(self.native_layer(self.layer)!=target)
            loc=np.unravel_index(delta,target.shape)
            self.protect(s,self.layer,{d:q for d,q in zip([i for i in range(3) if i!=self.dim],loc[::-1])})
        mask_editor_state(s,self.data.shape,self.dim,self.k,target,self.data,self.controls_for("ROI"),self.layer)
        self.commit(s,title+" • "+TITLES[self.layer])
        self.msg("Срез сохранён. Можно продолжать разметку.")

    def clear_slice(self):
        if self.pending:
            self.reset_pen()
        elif self.layer=='ROI':
            s=copy.deepcopy(self.state)
            s['roi'].pop(self.index,None)
            s['autoR']=sorted(set(s['autoR'])-{self.index})
            s['islands'].pop(str(self.index),None)
            self.commit(s,"Очистка среза ROI")
        elif self.native_layer('ROI').any():self.apply_mask(np.zeros_like(self.native_layer(self.layer)),"Очистка среза",True)
        self.draw()

    def fill(self):
        self.no_pending()
        s=copy.deepcopy(self.state)
        note=""
        if self.layer=='ROI':
            n=fill_roi(s)
            if s['islands']:
                note=" На "+str(len(s['islands']))+" срезах взята единая наружная граница."
        else:
            self.book(s,self.dim)
            ids=self.in_roi(self.dim)
            n=interpolate_layer(s,self.controls_for('ROI'),self.dim,ids,self.layer)
        self.commit(s,"Заполнение • "+TITLES[self.layer])
        self.tool='Точки'
        self.only.setChecked(False)
        self.visible[self.layer]=True
        self.set_options()
        self.draw()
        self.arm()
        self.msg(f"Заполнено срезов — {n}. Точки можно перемещать."+note)


    def review_status(self):
        if 'reviewCounts' not in self.cache:
            box=self.region()[0]
            a=self.controls_for('AutoCallusBV')[box]
            bv=count(self.controls_for('BV')[box])
            total=count(a)
            uncertain=count(self.controls_for('Uncertain')[box])
            vol=total*abs(float(np.linalg.det(self.A[:3,:3])))
            self.cache['reviewCounts']=(total,bv,vol,uncertain)
        total,bv,vol,uncertain=self.cache['reviewCounts']
        n=count(self.native_layer('AutoCallusBV'))
        pct=num(100*total/bv) if bv else '—'
        self.showMissing.setEnabled(True)
        self.showMissing.setChecked(bool(self.visible['AutoCallusBV']))
        self.missingStats.setText(f"На срезе {n} вокс.\nВсего {num(vol)} мм³ ({pct} % BV)" if bv else "В области нет вокселей BV")
        self.missingStats.setToolTip(f"Из мозоли автоматически на активном срезе — {n} вокс. Во всей области — {total} из {bv} вокселей BV.")
        for b in (self.findMissing,self.nextMissing):b.setEnabled(total>0)
        self.findUncertain.setVisible(uncertain>0)

    def goto_missing(self,advance=False,manual=False):
        self.no_pending()
        if self.drag or self.page not in (1,2):return
        edit=self.page==1
        if manual and not edit:return
        key='Uncertain' if manual else 'AutoCallusBV'
        box=self.region()[0]
        ids=self.in_roi(self.trans)
        # Editor masks are in native coordinates. Report masks already use this box.
        mask=self.controls_for(key)[box] if edit else self.result[1][key]
        target=review_target(mask,box,self.trans,ids,int(self.cross[self.trans]) if advance else None)
        if target is None:
            self.msg("В ROI нет участков «Неясно»." if manual else "В BV нет автоматических добавок к мозоли.")
            return
        k,ijk,n,num_slices=target
        if edit:
            if manual:
                if self.layer!='Uncertain':self.choose_layer('Uncertain')
                self.tool='Ластик'
            elif self.layer!='Cortex':
                self.choose_layer('Cortex')
            elif self.tool=='Ластик':
                self.tool='Кисть'
            self.editMissing=not manual
            self.visible[self.layer]=True
        else:
            # Opening the editor after a result jump should retain the same slice.
            self.editMissing=True
            self.editlayer='Cortex'
        self.cross=ijk
        self.centers=[ijk.astype(float),ijk.astype(float)]
        if self.long==self.trans:self.long=self.first
        self.first=self.trans
        self.pane=0
        self.visible['AutoCallusBV']=not manual
        self.only.setChecked(False)
        self.set_options()
        self.jump(k)
        if edit:self.arm()
        tag=f"ROI {ids.index(k)+1}/{len(ids)} · КТ {k+1}"
        if manual:
            self.msg(f"{tag} · «Неясно» — {n} вокс. Включён ластик. Метки ещё не изменены.")
        elif edit:
            self.msg(f"{tag} · Авто {n} вокс. Срезов с добавкой — {num_slices}. Слой «{TITLES[self.layer]}».")
        else:
            self.msg(f"{tag} · Авто {n} вокс. Для правки откройте «2 Разметка».")

    def show_results(self):
        box,parts,m,cm=self.result
        self.value.setText(num(m['BVTV_pct'])+" %")
        self.totals.setText(f"{slab_name(self.state)}\nВся кость BV    {num(m['BV_mm3'])} мм³\nОбъём анализа TV    {num(m['TV_mm3'])} мм³\nИсключено из ROI    {num(m['excluded_pct'])} %")
        self.callabel.setText("Кортикал    "+num(cm['CortexMarkedBV_mm3'])+" мм³\nРасчётная мозоль    "+num(cm['CallusBV_mm3'])+" мм³   ·   "+num(cm['CallusBV_over_TV_pct'])+" % TV\n  По контуру    "+num(cm['ManualCallusBV_mm3'],3)+" мм³\n  Автоматически    "+num(cm['AutoCallusBV_mm3'],3)+" мм³\nНеясно в BV    "+num(cm['UncertainBV_mm3'])+" мм³")
        self.goMissing.setEnabled(cm['AutoCallusBV_n']>0)
        self.alerts.setText(" ".join(m['flags']+cm['flags']) or "Пропуски в разметке кортикала увеличивают оценку мозоли. Весь оранжевый объём уже включает автоматическую часть.")
        self.cache.pop('display',None)
        self.publish()

    def result_visibility(self):
        if not self.outseg or not self.result:return
        d=self.outseg.GetDisplayNode()
        for k in self.result[1]:
            key='CallusROI' if k=='CallusBV' else k
            visible=not self.only.checked and self.visible.get(key,False)
            d.SetSegmentVisibility(sid_for(self.outseg,k),visible)
        show(self.outseg,True)

    def make_snapshot(self,role,values,visible=()):
        """Only refresh the script's generated snapshots, never an input or a legacy segmentation."""
        key='outseg' if role=='outputs' else 'workseg'
        desc="Result" if role=='outputs' else "Layers"
        role="result20" if role=="outputs" else "layers20"
        name=f"RCT20 {self.animal} | {desc}"
        seg=getattr(self,key,None)
        if seg and slicer.mrmlScene.IsNodePresent(seg):
            require(seg.GetAttribute(PREFIX+'role')==role and seg.GetNodeReferenceID(PREFIX+'CT')==self.vol.GetID(),
                    "Сцена изменилась. Откройте её заново.")
            show(seg,False)
            seg.GetSegmentation().RemoveAllSegments()
        else:
            seg=create_seg(self.vol,name)
            tag(seg,self.vol,self.animal,role)
            setattr(self,key,seg)
        seg.SetName(name)
        seg.SetAttribute(PREFIX+'status','stale')
        d=seg.GetDisplayNode()
        d.SetVisibility2DFill(False)
        d.SetVisibility2DOutline(True)
        d.SetVisibility3D(False)
        for k,mask in values:
            sid=add_mask(seg,self.vol,k,mask)
            d.SetSegmentVisibility(sid,k in visible)
        seg.SetAttribute(PREFIX+'status','current')
        show(seg,bool(visible))
        return seg

    def publish(self):
        box,parts,m,cm=self.result
        self.make_snapshot('outputs',((k,embed(t,box,self.data.shape)) for k,t in parts.items()),
                           ('ROI','Guard','Cortex','Metal','CallusBV','Uncertain'))
        self.outseg.SetAttribute(PREFIX+'method',METHOD)
        self.outseg.SetAttribute(PREFIX+'summary',json.dumps([m,cm],default=dumpable,allow_nan=False,ensure_ascii=True))

    def store_layers(self):
        def items():
            for k in CAL_RAW:yield k,expand(self.state['raw'][k],self.data.shape)
            if self.result:
                box,parts,_,_=self.result
                yield 'Metal',embed(parts['Metal'],box,self.data.shape)
            elif roi_ready(self.state) and all(len(line)==2 for line in self.state['lines'].values()):
                try:box,roi,c,B=self.region()
                except ValueError:return
                marked=self.data>=UPPER
                marked.ravel()[self.state['metalOff']]=False
                marked.ravel()[self.state['metalOn']]=True
                yield 'Metal',embed(marked[box]&roi,box,self.data.shape)
        if self.workseg or self.state['roi'] or any(len(a) for a in self.state['raw'].values()):
            self.make_snapshot('layers',items())

    def prepare_save(self):
        self.alive()
        self.no_pending()
        self.pull_live()
        self.poll()
        self.stop()
        require(np.allclose(geometry(self.vol),self.A,atol=1.e-6,rtol=0) and
                self.hash==digest(slicer.util.arrayFromVolume(self.vol)),
                "Том КТ изменился. Откройте исходную сцену перед расчётом.")
        self.write_lines()
        self.persist()
        if self.result is None and self.outseg:
            self.outseg.SetAttribute(PREFIX+'status','stale')
            self.outseg.SetName(f"RCT20 {self.animal} | Previous result")
            show(self.outseg,False)
        self.store_layers()

    def save_scene(self,path):
        require(not path.exists(),"Файл с таким именем уже есть.")
        require(slicer.util.saveScene(str(path),{}),"Slicer не смог записать сцену. Выберите другую папку.")
        require(zipfile.is_zipfile(path),"Не удалось проверить сохранённую сцену.")
        with zipfile.ZipFile(path) as z:
            require(any(k.lower().endswith('.mrml') for k in z.namelist()) and z.testzip() is None,
                    "Сцена записана не полностью. Сохраните ещё одну копию.")

    def folder(self,title):
        target=qt.QFileDialog.getExistingDirectory(self.win,title,getattr(self,'lastfolder',''))
        if not target:return None
        self.lastfolder=str(target)
        return Path(target)

    def save_copy(self):
        self.no_pending()
        folder=self.folder("Куда сохранить новую копию сцены")
        if folder is None:return
        self.remove_preview()
        try:
            self.prepare_save()
            path=folder/(self.animal+'_work_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.mrb')
            self.save_scene(path)
        finally:
            if self.page==1 and self.layer!='ROI':self.arm()
        self.msg("Копия сохранена. "+path.name)
        self.info.setToolTip(str(path))

    def write_run(self,root):
        self.alive()
        self.no_pending()
        self.pull_live()
        self.poll()
        self.result=report(self.state,self.data,self.A,self.region())
        self.publish()
        self.prepare_save()
        box,parts,m,cm=self.result
        ident=self.animal+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run=root/ident
        run.mkdir(exist_ok=False,parents=True)
        for seg,name in ((self.outseg,'result.seg.nrrd'),(self.workseg,'layers.seg.nrrd')):
            require(slicer.util.exportNode(seg,str(run/name),{},True),"Не удалось записать "+name)
        self.save_scene(run/(ident+'.mrb'))
        row=dict(animal=self.animal,version=METHOD,run=ident,date=stamp(),review='EXPLORATORY',
                 outer_mm3=m['outer_mm3'],TV_mm3=m['TV_mm3'],BV_mm3=m['BV_mm3'],BVTV_pct=m['BVTV_pct'],
                 excluded_pct=m['excluded_pct'],restored_to_BV_n=m['restored_to_BV_n'],
                 callus=cm['state'],CallusBV_mm3=cm['CallusBV_mm3'],CallusBV_over_TV_pct=cm['CallusBV_over_TV_pct'],
                 CortexMarkedBV_mm3=cm['CortexMarkedBV_mm3'],slices_CallusBV=cm['slices_CallusBV'],slices_TV=cm['slices_TV'],
                 flags=' | '.join(m['flags']+cm['flags']))
        fields18=set(row)
        row.update(roi_key=roi_id(self.state),roi_mode=orient_mode(self.state),roi_half_mm=half_width(self.state),
                   roi_width_mm=2*half_width(self.state),UncertainBV_mm3=cm['UncertainBV_mm3'],
                   CallusBV_over_BV_pct=cm['CallusBV_over_BV_pct'],AutoCallusBV_n=cm['AutoCallusBV_n'],
                   AutoCallusBV_mm3=cm['AutoCallusBV_mm3'],ManualCallusBV_mm3=cm['ManualCallusBV_mm3'],
                   AutoCallusBV_over_BV_pct=cm['AutoCallusBV_over_BV_pct'],TwinBV_n=cm['TwinBV_n'],
                   Cortex_below_threshold_n=cm['Cortex_below_threshold_n'],
                   ManualCallus_below_threshold_n=cm['ManualCallus_below_threshold_n'])
        record=dict(animal=self.animal,software=VER,protocol=protocol_for(self.state),callus_definition=dict(CAL_SPEC,roi_key=roi_id(self.state)),ct_hash=self.hash,
                    ijk_to_ras=self.A,native_shape_kji=self.data.shape,lines_ras_mm=self.state['lines'],
                    plane_basis=axes(self.state)[1],levels=[dict(z_mm=level_mm(self.state,i),vertices_mm=p,source='fill' if i in self.state['autoR'] else 'manual') for i,p in sorted(self.state['roi'].items())],
                    filled_roi_adjustments=self.state['islands'],native=self.scopes(),edits=self.state['manual'],
                    filled=self.state['auto'],annotation_dimension=self.state['orientation'],bookmarks=self.state.get('books',{}),
                    voxel_counts={k:count(x) for k,x in parts.items()},
                    BVTV=m,callus=cm,summary=row,limitations='Research use. Missing cortex increases the estimated callus. Automatic component is part of CallusBV. No clinical validation.')
        with (run/'result.json').open('x',encoding='utf-8') as f:
            json.dump(record,f,allow_nan=False,default=dumpable,indent=2,ensure_ascii=False)
        def save_table(dst,rows,keys):
            with dst.open('x',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=keys,delimiter=';',extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)
        save_table(run/'result.csv',[row],list(row))
        rows=[]
        for path in sorted(root.glob('R*_*_*/result.json')):
            try:
                entry=json.loads(path.read_text(encoding='utf-8-sig'))['summary']
                if entry.get('version')==METHOD and entry.get('roi_key')==roi_id(self.state) and fields18<=set(entry):rows.append(entry)
            except (OSError,ValueError,TypeError,KeyError,AttributeError):continue
        for line in rows:
            line['repeated']=sum(other['animal']==line['animal'] for other in rows)>1
        save_table(run/('series_RCT4_1_'+roi_id(self.state)+'.csv'),rows,list(row)+['repeated'])
        make_report(run/'report.html',self.animal,self.state,self.data,self.A,self.result,self.scopes(),ident,rows)
        return run

    def export(self):
        self.no_pending()
        folder=self.folder("Общая папка для результатов серии")
        if folder is None:return
        run=self.write_run(folder)
        self.msg("Откройте report.html в папке "+run.name)
        qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(run/'report.html')))
        self.info.setToolTip(str(run))


from slicer.ScriptedLoadableModule import ScriptedLoadableModule, ScriptedLoadableModuleWidget

def open_rabbit_ct():
    previous=getattr(slicer,"_rabbitCTWindow",None)
    if previous:
        try:
            if hasattr(previous,'shutdown'):previous.shutdown()
            previous.win.close()
        except RuntimeError:pass
    w=RabbitWindow()
    slicer._rabbitCTWindow=w
    if slicer.util.mainWindow():
        corner=slicer.util.mainWindow().mapToGlobal(qt.QPoint(18,115))
        if w.page<1:w.win.move(corner)
    w.win.show()
    w.win.raise_()
    w.win.activateWindow()
    return w

class RabbitCT_2_2(ScriptedLoadableModule):
    def __init__(self,parent):
        super().__init__(parent)
        parent.title="Rabbit CT 2.2"
        parent.categories=["Quantification"]
        parent.helpText="Загрузите КТ или сцену одного животного, затем откройте мастер."
        parent.acknowledgementText="Исследовательская версия."

class RabbitCT_2_2Widget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.button=qt.QPushButton("Открыть Rabbit CT 2.2")
        self.button.connect('clicked()',lambda:open_rabbit_ct())
        self.layout.addWidget(self.button)
        self.layout.addStretch(1)

if __name__=="__main__":
    open_rabbit_ct()



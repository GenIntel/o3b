"""Per-split overrides of od3d's Omni6DPose -> UCO3D orientation table."""
from types import SimpleNamespace

import torch

from o3b.dataset.housecorr3d.dataset import HouseCorr3D
from o3b.dataset.housecorr3d.omni6dpose_uco3d import (
    MAP_CATEGORIES_OBJ_ORIENT_OMNI6DPOSE_TO_UCO3D as BASE,
    MAP_CATEGORIES_OBJ_ORIENT_OMNI6DPOSE_TO_UCO3D_SPLIT as SPLIT,
    obj_orient_omni6dpose_to_uco3d, omni6dpose_split,
)

T_GL = [[0., 0., 1., 0.], [0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 0., 1.]]


def test_entries_are_rotations_of_known_categories_and_differ_from_base():
    assert set(SPLIT) == {"rope", "sope"}
    for split, table in SPLIT.items():
        for cat, entry in table.items():
            M = torch.tensor(entry, dtype=torch.float32)
            assert cat in BASE, (split, cat)
            assert torch.equal(M @ M.T, torch.eye(3)) and torch.det(M).item() == 1.0, (split, cat)
            assert entry != BASE[cat], (split, cat)


def test_lookup():
    assert obj_orient_omni6dpose_to_uco3d("book", "rope", True) == SPLIT["rope"]["book"]
    assert obj_orient_omni6dpose_to_uco3d("book", "sope", True) == BASE["book"]      # no SOPE entry
    assert obj_orient_omni6dpose_to_uco3d("table_tennis_bat", "sope", True) == BASE["table_tennis_bat"]  # ROPE only
    assert obj_orient_omni6dpose_to_uco3d("book", "rope", False) == BASE["book"]     # switch off
    assert obj_orient_omni6dpose_to_uco3d("book", None, True) == BASE["book"]        # split unknown
    assert obj_orient_omni6dpose_to_uco3d("chair", "rope", True) is None             # no entry at all
    assert omni6dpose_split(True) == "rope" and omni6dpose_split(False) == "sope"
    assert omni6dpose_split(None, "real/scene/0001/3") == "rope"
    assert omni6dpose_split(None, "synthetic/00_train/0000/17") == "sope"
    assert omni6dpose_split(None, "elsewhere/0") is None


def _mapped_pose(category, filter_is_real, overrides):
    ds = HouseCorr3D.__new__(HouseCorr3D)
    ds.cfg = SimpleNamespace(obj_gl_tform4x4_obj_raw=T_GL, filter_is_real=filter_is_real,
                             extra={"map_obj_orient_to_uco3d": True, "map_obj_orient_split_overrides": overrides})
    item = SimpleNamespace(category=category, frame_id="x/0", cam_tform4x4_obj=torch.eye(4), obj_ncds0c_tform4x4_obj=None,
                           obj_size3d=None, mesh=None, obj_kpts3d=None, obj_syms=None, obj_bbox3d=None, cam_bbox3d=None,
                           cam_tform4x4_obj_ncds=None, obj_axis6d_sym=None, obj_kpts3d_syms=None)
    return ds._apply_uco3d_category_frame(item).cam_tform4x4_obj[:3, :3]


def test_switch_is_on_by_default():
    ds = HouseCorr3D.__new__(HouseCorr3D)
    ds.cfg = SimpleNamespace(obj_gl_tform4x4_obj_raw=T_GL, filter_is_real=True, extra={"map_obj_orient_to_uco3d": True})
    item = SimpleNamespace(category="book", frame_id="x/0", cam_tform4x4_obj=torch.eye(4), obj_ncds0c_tform4x4_obj=None,
                           obj_size3d=None, mesh=None, obj_kpts3d=None, obj_syms=None, obj_bbox3d=None, cam_bbox3d=None,
                           cam_tform4x4_obj_ncds=None, obj_axis6d_sym=None, obj_kpts3d_syms=None)
    assert torch.allclose(ds._apply_uco3d_category_frame(item).cam_tform4x4_obj[:3, :3], _mapped_pose("book", True, True))
    assert obj_orient_omni6dpose_to_uco3d("book", "rope") == SPLIT["rope"]["book"]


def test_loader_applies_the_split_entry_unless_switched_off():
    G = torch.tensor(HouseCorr3D._OBJ_GL_TFORM_UCO3D)
    T_gl = torch.tensor(T_GL)[:3, :3]
    frame = lambda M: (G @ torch.tensor(M, dtype=torch.float32) @ T_gl.T).T          # pose @ inv(T_extra), pose = identity
    assert torch.allclose(_mapped_pose("book", True, False), frame(BASE["book"]))
    assert torch.allclose(_mapped_pose("book", True, True), frame(SPLIT["rope"]["book"]))
    assert torch.allclose(_mapped_pose("book", False, True), frame(BASE["book"]))
    assert torch.allclose(_mapped_pose("magnet", False, True), frame(SPLIT["sope"]["magnet"]))
    assert torch.allclose(_mapped_pose("magnet", True, True), frame(BASE["magnet"]))

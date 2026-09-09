"""Capture aligned BraTS ablation overlays from 3D Slicer.

This script is intended to be launched by Slicer's embedded Python:

    Slicer --python-script scripts/capture_slicer_ablation_views.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import qt
import slicer
from scipy.ndimage import label


REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = REPO_ROOT / "runs" / "slicer_ablation_qualitative" / "inputs"
OUTPUT_ROOT = REPO_ROOT / "runs" / "slicer_ablation_qualitative" / "screenshots"

CASES = [("049", 94), ("002", 68), ("091", 71)]
METHODS = [
    ("FLAIR", None),
    ("GT", "GT.nii.gz"),
    ("wo_all", "wo_all.nii.gz"),
    ("wo_fg_gim", "wo_fg_gim.nii.gz"),
    ("wo_cg_gfm", "wo_cg_gfm.nii.gz"),
    ("wo_fdfm", "wo_fdfm.nii.gz"),
    ("ours", "ours_8667.nii.gz"),
]


def create_brats_color_table():
    color_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", "BraTS2020Colors")
    color_node.SetTypeToUser()
    color_node.SetNumberOfColors(5)
    color_node.SetColor(0, "Background", 0.0, 0.0, 0.0, 0.0)
    color_node.SetColor(1, "Necrotic and non-enhancing tumor", 0.94, 0.12, 0.09, 1.0)
    color_node.SetColor(2, "Edema", 0.30, 1.0, 0.12, 1.0)
    color_node.SetColor(3, "Unused", 0.0, 0.0, 0.0, 0.0)
    color_node.SetColor(4, "Enhancing tumor", 1.0, 0.93, 0.10, 1.0)
    color_node.NamesInitialisedOn()
    return color_node


def save_view(view, path: Path) -> None:
    slicer.app.processEvents()
    view.forceRender()
    slicer.app.processEvents()
    pixmap = qt.QPixmap.grabWidget(view)
    if not pixmap.save(str(path)):
        raise RuntimeError(f"Failed to save Slicer screenshot: {path}")


def set_flair_window_level(volume_node) -> None:
    values = slicer.util.arrayFromVolume(volume_node)
    foreground = values[values != 0]
    if foreground.size == 0:
        return
    low, high = np.percentile(foreground, [1.0, 99.5])
    display = volume_node.GetDisplayNode()
    display.AutoWindowLevelOff()
    display.SetWindow(float(high - low))
    display.SetLevel(float((high + low) / 2.0))


def capture_case(case_number: str, axial_index: int, color_node) -> None:
    case_id = f"BraTS20_Training_{case_number}"
    case_dir = INPUT_ROOT / case_id
    case_out = OUTPUT_ROOT / case_id
    case_out.mkdir(parents=True, exist_ok=True)

    flair_node = slicer.util.loadVolume(str(case_dir / "flair.nii.gz"))
    if flair_node is None:
        raise RuntimeError(f"Could not load FLAIR for {case_id}")
    flair_node.SetName(f"{case_id}_FLAIR")
    set_flair_window_level(flair_node)

    label_nodes = {}
    for method, filename in METHODS:
        if filename is None:
            continue
        node = slicer.util.loadLabelVolume(str(case_dir / filename))
        if node is None:
            raise RuntimeError(f"Could not load {filename} for {case_id}")
        node.SetName(f"{case_id}_{method}")
        node.GetDisplayNode().SetAndObserveColorNodeID(color_node.GetID())
        label_nodes[method] = node

    # Slicer returns label arrays in [K, J, I] order.  Compute the crop from
    # the displayed axial slice, not the full 3D tumor extent; otherwise small
    # superior/inferior tumor tips are under-zoomed.
    gt_array = slicer.util.arrayFromVolume(label_nodes["GT"])
    gt_slice = gt_array[axial_index]
    components, component_count = label(gt_slice > 0, structure=np.ones((3, 3), dtype=np.uint8))
    if component_count:
        component_sizes = np.bincount(components.ravel())
        component_sizes[0] = 0
        crop_mask = components == int(component_sizes.argmax())
    else:
        crop_mask = gt_slice > 0
    jj, ii = np.where(crop_mask)
    if ii.size == 0:
        raise RuntimeError(f"GT is empty at axial index {axial_index} for {case_id}")
    center_x = float((ii.min() + ii.max()) / 2.0)
    center_y = float((jj.min() + jj.max()) / 2.0)
    lesion_span = float(max(ii.max() - ii.min() + 1, jj.max() - jj.min() + 1))

    layout_manager = slicer.app.layoutManager()
    layout_manager.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
    slice_widget = layout_manager.sliceWidget("Red")
    slice_node = slice_widget.mrmlSliceNode()
    slice_node.SetOrientationToAxial()
    slice_logic = slice_widget.sliceLogic()
    composite = slice_logic.GetSliceCompositeNode()
    composite.SetBackgroundVolumeID(flair_node.GetID())
    composite.SetForegroundVolumeID(None)
    composite.SetLabelOpacity(0.72)

    slice_view = slice_widget.sliceView()
    slice_view.setRenderPaused(False)

    for method, _filename in METHODS:
        composite.SetLabelVolumeID(label_nodes[method].GetID() if method in label_nodes else None)

        slice_logic.FitSliceToAll()
        slice_logic.SetSliceOffset(float(axial_index))
        save_view(slice_view, case_out / f"{case_id}_z{axial_index:03d}_{method}_full.png")

        # Keep the lesion at roughly 65-70% of the square zoom panel, with a
        # minimum field of view that preserves a small amount of anatomy.
        zoom_size = max(40.0, lesion_span * 1.45)
        current_fov = slice_node.GetFieldOfView()
        aspect = max(slice_view.width, 1) / max(slice_view.height, 1)
        slice_node.SetFieldOfView(zoom_size * aspect, zoom_size, current_fov[2])
        slice_node.JumpSliceByCentering(center_x, center_y, float(axial_index))
        save_view(slice_view, case_out / f"{case_id}_z{axial_index:03d}_{method}_zoom.png")

    for node in label_nodes.values():
        slicer.mrmlScene.RemoveNode(node)
    slicer.mrmlScene.RemoveNode(flair_node)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        annotations = slicer.modules.DataProbeInstance.infoWidget.sliceAnnotations
        annotations.sliceViewAnnotationsEnabled = False
        annotations.updateSliceViewFromGUI()
    except AttributeError:
        pass
    color_node = create_brats_color_table()
    for case_number, axial_index in CASES:
        capture_case(case_number, axial_index, color_node)
    print(f"SLICER_CAPTURE_COMPLETE={OUTPUT_ROOT}")
    slicer.util.exit()


main()

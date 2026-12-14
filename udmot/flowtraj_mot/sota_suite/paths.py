"""All machine-specific defaults in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / 'udmot/flowtraj_mot/artifacts/sota_suite'
DATASETS = {
    'sevx_unseen': ROOT / 'udmot/data_dev/sevx_unseen',
    'scene32': ROOT / 'udmot/data_dev/ces_v2_scene_val32',
}
EXPECTED_SEQUENCES = {'sevx_unseen': 224, 'scene32': 32}
TRAIN_ROOT = ROOT / 'udmot/data/sev_extrap'
SOURCES = ('carla_all_views', 'carla_fixed4')
CHECKPOINT = ROOT / 'udmot/ckpt_links/base1.pth'
YOLO_PYTHON = Path('/home/abc/Mjm/miniconda3/envs/yolov8p2/bin/python')
NATIVE_PYTHON = Path('/home/abc/Mjm/miniconda3/envs/unirestore/bin/python')
YOLO_WEIGHTS = Path('/data/YoloV8-P2+UCMCtrack/pretrained/yolo11l.pt')
UCMC_ROOT = Path('/home/abc/ywx/wurenji_data/YoloV8-P2+UCMCtrack/third_party_UCMCTrack')
RESTORE_ROOT = Path('/home/abc/ywx/unirestore_trackfomer_2026.7.14/uniresotre_trackfomer_2test/artifacts')
SD_TURBO = RESTORE_ROOT / 'huggingface/stabilityai/sd-turbo'
STAGE1 = RESTORE_ROOT / 'checkpoints/unirestore/unirestore_stage1.ckpt'
STAGE2 = RESTORE_ROOT / 'checkpoints/unirestore/unirestore_stage2.ckpt'
NULL_EMBEDDING = RESTORE_ROOT / 'checkpoints/initialization/sd_null_emb.pt'
RUNNER = Path(__file__).with_name('run.py')


def native_import_paths():
    """Expose native imports without editing MOTIP or the parent package."""
    import sys
    for path in (ROOT, ROOT / 'udmot/MOTIP', ROOT / 'udmot/MOTIP/models/ops'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

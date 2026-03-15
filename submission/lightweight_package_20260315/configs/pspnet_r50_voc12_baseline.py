_base_ = [
    '../third_party/mmsegmentation/configs/_base_/models/pspnet_r50-d8.py',
    '../third_party/mmsegmentation/configs/_base_/datasets/pascal_voc12_aug.py',
    '../third_party/mmsegmentation/configs/_base_/default_runtime.py',
    '../third_party/mmsegmentation/configs/_base_/schedules/schedule_20k.py',
]

crop_size = (512, 512)
data_root = 'data/VOCdevkit/VOC2012'
checkpoint_file = 'open-mmlab://resnet50_v1c'

norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(size=crop_size)

model = dict(
    data_preprocessor=data_preprocessor,
    pretrained=checkpoint_file,
    backbone=dict(
        norm_cfg=norm_cfg,
        norm_eval=False,
    ),
    decode_head=dict(
        num_classes=21,
        norm_cfg=norm_cfg,
    ),
    auxiliary_head=dict(
        num_classes=21,
        norm_cfg=norm_cfg,
    ),
)

train_dataloader = dict(
    batch_size=4,
    num_workers=0,
    persistent_workers=False,
)

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
)

test_dataloader = val_dataloader

default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=0),
    dist_cfg=dict(backend='gloo'),
)
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer',
)
log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False

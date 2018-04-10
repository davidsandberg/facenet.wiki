This page describes how to train an Inception-ResNet-v1 model
using the [MS-Celeb-1M](https://msceleb.github.io/) dataset.


`python src/freeze_graph.py ~/models/export/20170511-185253/ ~/models/export/20170511-185253/20170511-185253.pb`


`python src/calculate_filtering_metrics.py ~/datasets/msceleb/msceleb_mtcnnalign_182_160 ~/models/export/20170511-185253/20170511-185253.pb ~/filtering_metrics_msceleb_20170511-185253.hdf`


```
Model directory: /home/david/models/export/20170511-185253/
Metagraph file: model-20170511-185253.meta
Checkpoint file: model-20170511-185253.ckpt-80000
Converted 490 variables to const ops.
7572 ops in the final graph: /home/david/models/export/20170511-185253/20170511-185253.pb
```

# Third-party code

This repository vendors three network definitions. Each file keeps its upstream licence.

| File | Origin | Licence |
|---|---|---|
| `bakeoff/archs/srvgg.py`, `submission/srvgg_arch.py` | Real-ESRGAN, `realesrgan/archs/srvgg_arch.py` (Copyright 2021 Xintao Wang) | BSD-3-Clause, `licenses/BSD-3-Clause-RealESRGAN.txt` |
| `bakeoff/archs/rrdbnet.py` | APISR, `architecture/rrdb.py` (itself from BasicSR, Apache-2.0) | GPL-3.0, `licenses/GPL-3.0.txt` |
| `bakeoff/archs/fbcnn_arch.py` | FBCNN, `models/network_fbcnn.py` | Apache-2.0, `licenses/Apache-2.0.txt` |

Local changes are listed in the header of each file.

Pretrained weights are not included. `bakeoff/weights/download.sh` fetches them from their upstream releases, and
`bakeoff/weights/README.md` lists their licences and checksums.

The remaining code in this repository has no licence chosen yet.

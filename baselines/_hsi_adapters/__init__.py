"""第三方多源模型适配层（共享实现，不是可训练基线）。

现役适配基线 `baselines/{ncglf2,dcmnet,thsgr,s2atnet}/model.py` 从这里导入具体模型：
- `ncglf2_patch.py`：NCGLF2（Information Fusion 2024，原生含 GRSS-DFC-2007 MSI–SAR）
- `dcmnet_patch.py`：DCMNet（TGRS 2025）——vendor 路由/Cell/分类头原样使用，重写光谱与 SAR 编码器
- `thsgr_patch.py`：THSGR（TGRS 2026）
- `s2atnet_patch.py`：S²ATNet（GRSL 2025）

2026-12-11 已将暂不入主表的 `mft_patch.py`、`dffnet_patch.py`、`gfsfn_patch.py` 归档至 `archive/`。
HSLiNets（2026-11-02）与 M2Heat（2026-12-11）已移除。

上游代码快照在 `vendor/<Name>-original/`，本目录只做通道/接口/形状适配。
基线索引见 `baselines/README.md`。
"""

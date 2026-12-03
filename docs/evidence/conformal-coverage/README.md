# 分割共形预测的秩与覆盖

页面在 uncertainty-calibration.html 的 conformal-coverage 小节。可从仓库根目录运行。

    python3 -B docs/evidence/conformal-coverage/check.py

先把十条互异分数中的每一条轮流作为新分数，剩余九条校准。九个秩通过，出现并列时也可能多通过。八条校准记录对 90% 名义覆盖会选择第九阶，按定义返回全部标签。

随后精确枚举九条校准记录可能包含的稀有组个数，比较校准和测试分布相同、测试中稀有组增多的两种情形。页面数值由这个固定二分类模型构造。可交换性下的结论是对校准样本与新样本联合随机时的边际覆盖保证。真实业务仍要给出标签空间、组别和部署抽样口径。[Sadinle、Lei 与 Wasserman，§4.3](https://arxiv.org/pdf/1609.00451v2#page=21) · [Romano、Sesia 与 Candès，§2.2 与定理 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/244edd7e85dc81602b7615cd705545f5-Paper.pdf#page=4)

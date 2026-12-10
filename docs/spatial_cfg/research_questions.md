# 后续研究问题

这些问题保留为下一阶段研究入口，不要求本轮全部解决。
本轮实际结果和证据路径统一见 [综合实验报告](experiment_report.md)。

1. **Guidance magnitude 与 reconstructability 的关系？**
   对比绝对误差、相对 magnitude 归一化误差和空间散点；不能把高强度直接当作难恢复标签。
2. **不计算完整当前 Guidance，如何得到可靠 Error Map？**
   比较 conditional 噪声结构、conditional clean latent、深层条件特征和稀疏插值分歧。
   区分信息因果可获得与实际获取开销可忽略。
3. **Periodic refresh 和历史误差是否可用于 Selection？**
   评估1/2/3/5步有效期、刷新2/3/5/10步的排序能力和额外成本。
   未来应在真实稀疏轨迹上重复，而不是直接沿用完整 teacher 的时间稳定性。
4. **少量 validation anchors 能否支持自适应数值采样？**
   同总预算比较随机/准均匀/验证引导/Oracle补充；实际模型改变 anchor 集合后，旧预测是否仍可用是独立问题。
5. **条件分支语义特征能否帮助选择和恢复？**
   比较0/13/27层统计与 clean-latent 结构；如果深层更有信息，必须测量提取和恢复开销。
6. **更强 Recovery 是否值得？**
   当前双线性与 IDW 是无训练基线。后续可比较 joint bilateral、条件特征引导插值或轻量CNN；
   应将纯空间恢复上限与稀疏网络本身的上下文偏差分开。
7. **Matched-Support 能否抵消共有计算偏差？**
   除 bias cosine，还要看 `||b_c-b_u||/||b_u||`、恢复后的真实 G 误差、图像和额外条件分支成本。
8. **Coarse + Local Detail Guidance 能否真正稀疏计算？**
   未来可先保留完整空间上下文，再只稀疏计算 query/部分层/无条件残差；不能用两次全图前向冒充加速。
9. **多轮 adaptive sampling 的额外 forward 和上下文变化会否抵消收益？**
   用 wall-clock 成本而非 token 预算作最终判据。每次增补 anchor 应重新量化旧 anchor 的预测漂移。
10. **能否只用当前条件信息判断哪里需要独立 U 计算？**
    先以简单规则建立真实稀疏闭环，再考虑轻量预测器；训练/验证必须按原始 prompt 分离。

后续试验必须保持 baseline、提示词/seed、scheduler、精度和评估预处理一致，并同时记录负面结果。

本轮优先级：先解决真实稀疏forward的上下文保真；再用短期历史误差与当前插值分歧做Selection；
用闭环图像而非单独G相对误差决定去噪时间分配。具体支持证据与反例见综合报告。

# Experiment <ID>: <名称>

## 元数据

- 状态：planned / running / valid / invalid / superseded
- 对应任务：
- 日期：
- Git commit：
- 配置文件：
- 随机种子：
- GPU：
- 数据协议版本：

## 实验合同

- Research question：
- Hypothesis：
- Baseline：
- Only changed variable：
- Controlled variables：
- Dataset split：
- Primary metric：
- Secondary metrics：
- 支持假设的预先判据：
- 否定或削弱假设的预先判据：

## 运行命令

```powershell
# 写入实际执行命令
```

## 产物

- 日志：
- 权重：
- 结构化报告：
- 图表/可视化：

## 结果

| 指标 | 数值 |
|---|---:|
| Rank-1 | |
| mAP | |

必须按协议附 pair-level、query 加权和宏平均结果；不适用的行删除并说明。

## 有效性检查

- [ ] 训练/评测无 NaN 或未处理异常
- [ ] 使用了声明的配置和 commit
- [ ] 数据划分与协议正确
- [ ] 唯一变量符合实验合同
- [ ] 原始日志和产物存在
- [ ] 没有根据本次 test 结果回改配置后覆盖同一 ID

## 结论

结论类型：支持 / 部分支持 / 不支持 / 证据不足 / 实验无效。

论文可以声称：

论文不能声称：

下一步：

## 异常与失败案例

记录异常、负结果、pair 差异和不能解释的现象。不得只保留有利结果。

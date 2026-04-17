终端运行测试：
python scripts/ask_cli.py "问题"

eg.
python scripts/ask_cli.py "审计证据是指什么？"  Qwen3:8b  用时26.83s
python scripts/ask_cli.py "审计证据是指什么？"  gemma4:e4b 用时1.08.13s


前端启动命令：(关闭梯子)
streamlit run app.py

评测运行命令：
python scripts/run_evaluation.py --dataset data/eval_dataset.example.json --top-k 3

如果要跑完整 QA 评测：
python scripts/run_evaluation.py --dataset data/eval_dataset.example.json --top-k 3 --run-qa

建议你用这个实验方案比较参数：

固定 top_k=3，先比较：
chunk_size=300 overlap=50
chunk_size=500 overlap=100
chunk_size=800 overlap=150

选出检索命中率更高的一组后，再固定 chunk 参数比较：
top_k=2
top_k=3
top_k=5

如果你更关心最终回答质量，再对最优两组参数加 --run-qa 比较：
answer_source_rate
avg_keyword_overlap_ratio



先说含义：

chunk_size
每个 chunk 允许的最大字符数
overlap
前后两个 chunk 之间重复保留的字符数
比如：

chunk_size=500, overlap=100
表示每块大约 500 字，下一块会带上前一块末尾约 100 字，避免关键信息刚好被切断
我给这三组参数，主要是为了让你一次看到“小块 / 中块 / 大块”三种典型策略：

chunk_size=300, overlap=50
更偏细粒度
适合：

法规条文短
希望检索更精准
风险：
上下文容易不完整
模型回答时可能缺少前后条件
chunk_size=500, overlap=100
是当前这类法规文档比较稳的中间值
适合：

一条法规说明通常不会太短也不会太长
能兼顾“命中精度”和“上下文完整性”
这也是为什么我把它作为默认值
chunk_size=800, overlap=150
更偏大块
适合：

一条规则经常跨多句、多款
你更担心语义被切碎
风险：
检索时会把更多无关内容一起带进来
多个相近条文可能混在同一块里，降低区分度
这些值为什么是成套搭配的？
因为 overlap 通常不是单独定的，而是跟着 chunk_size 一起变化。经验上，overlap 常取 chunk_size 的约 15% 到 25% 左右，所以：

300 -> 50
500 -> 100
800 -> 150
这是一个比较常见、稳妥的范围，既能补一点上下文，又不会重复太多。

结合你这个项目的文档类型，我的判断是：

审计准则、规定、办法这类文本
往往是“条 + 款 + 解释句”
太小的 chunk
容易把完整条文拆碎
太大的 chunk
容易把多个相邻条款糅在一起
所以你这个项目最值得重点比较的，通常就是：

300/50
500/100
800/150
如果你想更系统一点，我建议下一轮实验用这个顺序：

先固定 top_k=3
比较：
300/50
500/100
800/150
选出检索命中率更高的一组
再固定 chunk 参数，比较：
top_k=2
top_k=3
top_k=5
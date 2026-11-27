# 智能数据异常检测 Agent

> 上传 CSV，用自然语言下指令，AI 自动调度算法完成查重、异常检测与可视化。
> **大模型只负责理解意图和调度，所有计算在本地由 Pandas 完成。**

## 为什么这样设计

| 痛点 | 解决方案 |
|---|---|
| 业务人员不懂 Python，无法快速排查数据异常 | 自然语言交互，Agent 自动选择并调用工具 |
| 直接问大模型会产生"数学计算幻觉" | 计算交给 Pandas + 3σ 算法，模型只转述工具返回的真实数字 |
| 上传原始表格给云端模型有泄露风险 | 原始数据仅在本地处理，只把统计结论传给模型 |

## 架构

```
用户自然语言指令
      ↓
app.py（视图层）      上传文件、渲染报告与图表
      ↓
agent.py（调度层）    DeepSeek 理解意图，决定调用哪个工具
      ↓
tools.py（执行层）    Pandas 精确计算：查重 / 3σ 检测 / 绘图
      ↓
config.py（配置层）   密钥与路径统一管理
```

**数据流**：上传 CSV → 本地保存 → 模型解析意图 → 调度工具做本地运算 →
工具返回文本结论 → 模型生成诊断报告 → 前端展示报告与图表。

## 技术栈

- **AI 框架**：LangChain（Agent + Function Calling）
- **大模型**：DeepSeek API（OpenAI 兼容协议，可替换为本地模型）
- **数据处理**：Pandas、NumPy、3σ 统计原则（拉依达准则）
- **可视化**：Matplotlib（Agg 后端，适配无界面环境）
- **前端**：Streamlit
- **工程化**：python-dotenv 密钥隔离、pytest 单元测试

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置密钥
cp .env.example .env        # Windows: copy .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY

# 3. 启动
streamlit run app.py
```

打开界面后可勾选"使用内置样例"直接体验——样例数据含 5 条重复行和 2 个异常值，
用于验证工具输出是否准确。

## 测试

```bash
python -m pytest tests/ -v
```

9 个单元测试覆盖：3σ 边界计算、零方差与样本不足的防呆、异常识别、
重复行计数、错误列名与非数值列的处理、文件缺失时的友好反馈。
**测试全部为本地纯计算，不需要 API Key。**

## 工程设计要点

### 1. 导入无副作用

```python
SYSTEM_PROMPT = """..."""      # 定义 → 模块顶层

def build_agent():             # 动作包在函数里
    settings = load_settings()
    ...

if __name__ == "__main__":     # 守卫 → 仅直接运行时执行自测
    ...
```

`import agent` 不会读取环境变量、不会建立模型连接、不会发起网络请求。
只有显式调用 `build_agent()` 才组装 Agent。

验证方式：

```bash
python agent.py            # 直接运行 → 执行自测，真实调用一次 API
python -c "import agent"   # 被导入 → 完全静默
```

### 2. 异常处理：包门口，不包房间

- **门口**（工具函数）：接收外部传入的路径与列名，用 try/except 兜住失败，
  返回文本反馈让 Agent 能读懂并自行纠正（例如列名写错时会列出可用列名）。
- **房间**（`compute_bounds` 纯计算）：不捕获异常，让 bug 暴露出来。

### 3. 路径与产物隔离

所有路径基于 `Path(__file__)` 定位，与启动时的工作目录无关。
上传文件进 `data/uploads/`，图表进 `outputs/plots/`，均已在 `.gitignore` 中排除。

### 4. 统计严谨性

3σ 原则假设数据近似正态分布。工具在报告中主动声明这一前提，
并提示长尾或含季节性的数据需结合业务阈值复核，避免把正常极值误判为异常。
同时对零方差、样本不足、非数值列做了防呆处理。

## 项目结构

```
.
├── app.py              前端视图层（Streamlit 入口）
├── agent.py            Agent 调度层
├── tools.py            工具执行层（三个 @tool）
├── config.py           配置与路径管理
├── data/
│   └── sample_orders.csv   内置样例（305 行，含 5 条重复 + 2 个异常）
├── tests/
│   └── test_tools.py       9 个单元测试
├── requirements.txt
├── .env.example        配置模板（真密钥写 .env，不提交）
└── .gitignore
```

## 已知局限与后续方向

- 3σ 原则对非正态分布数据不够稳健，后续可加入 IQR、孤立森林等方法对比。
- 目前只做单列检测，多列联合异常与时间序列季节性分解尚未支持。
- 缺少评测集与量化指标，下一步计划建立标注样本集，度量检出率与误报率。
- 前端为 Streamlit 原型，生产化需替换为 FastAPI 后端 + SSE 流式输出 + 容器部署。

## 许可

MIT

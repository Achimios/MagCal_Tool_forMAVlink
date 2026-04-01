# MagCal Tool — Claude Code 项目规范

> 自动加载：每次会话启动时读取本文件

---

## 📦 项目信息

**定位**: MAVLink 磁力计校准工具 (Python GUI + CLI)
**运行**: `python -m src.main` (GUI) 或 `python -m src.main -t tcp --host ...` (CLI)

---

## 🔧 构建与运行

```bash
# 激活虚拟环境
.venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 启动 GUI
python -m src.main

# CLI 模式
python -m src.main -t tcp --host 10.0.0.1 --port 5761
python -m src.main --from-csv test_mag.csv
```

---

## 📁 代码结构

```
src/
├── main.py          # 入口：argparse → GUI/CLI 分支
├── gui.py           # tkinter + matplotlib 3D 实时图
├── transport.py     # TCP/UDP/Serial/BLE 统一接口
├── mag_extract.py   # MAVLink 解析 → (mx, my, mz)
└── calibration.py   # 椭球拟合 + ArduPilot 参数输出
```

---

## 🧪 验证标准

修改代码后必须：
- [ ] `python -m py_compile src/*.py` — 语法检查
- [ ] GUI 模式能正常启动
- [ ] CLI 模式能读取 CSV 或串口

---

## 📐 代码规范

- 函数签名标注类型 (Type Hints)
- 新增功能同步更新 `1_程序结构.md`
- 算法改动同步更新 `2_数学原理.md`

---

## 🔗 相关文档

- [[1_程序结构]] — 完整模块调用关系
- [[2_数学原理]] — 椭球拟合推导
- [[磁力计校准工具]] — Obsidian 项目笔记

---

## ⚙️ Hooks 配置 (可选)

编辑后自动校验：
```json
{
  "hooks": {
    "OnFileEdit": {
      "py": "python -m py_compile"
    }
  }
}
```

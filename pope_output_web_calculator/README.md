# POPE Risk Navigator

心脏手术后新发心包积液风险预测网页评分工具。该版本基于 `C:/Users/ganhaoran/Desktop/output/` 中冻结导出的最终模型包生成，网页端仅接收最终入模变量，不展示训练集原始数据。

## 本地运行

```bash
cd C:\Users\ganhaoran\Desktop\瓣膜术后新发房颤\pope_output_web_calculator
pip install -r requirements.txt
streamlit run app.py
```

## 模型文件

网页运行依赖以下文件：

- `models/final_selected_calibrated_model_bundle.joblib`
- `models/feature_selection_artifact.joblib`
- `models/global_feature_importance.csv`
- `models/source_manifest.json`

当前模型包显示最终模型为 `MLP`，最终高风险阈值为 `32.35%`。网页预测时会先补齐训练时 136 个编码列，再使用训练阶段的 `StandardScaler`，最后按 10 个最终入模变量送入冻结模型和概率校准器。

## Streamlit Community Cloud 部署

1. 将 `pope_output_web_calculator` 文件夹上传到 GitHub 仓库。
2. 打开 Streamlit Community Cloud。
3. 选择该 GitHub 仓库。
4. Main file path 填写 `app.py`。
5. 确认 `requirements.txt`、`.streamlit/config.toml` 和 `models/` 文件夹已上传。
6. 点击 Deploy。
7. 构建完成后，Streamlit Cloud 会生成公开访问链接。

## Hugging Face Spaces 部署

1. 新建 Space，SDK 选择 Streamlit。
2. 上传本目录内所有文件和文件夹。
3. 确认 `app.py` 在 Space 根目录。
4. 等待自动构建完成。
5. 构建成功后复制 Space 页面链接。

## 免责声明

This tool is intended for research and model presentation use only. It should not replace clinical judgement, echocardiographic assessment, local protocols, or individualized postoperative management.


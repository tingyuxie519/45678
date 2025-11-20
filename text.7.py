import openai
import json
import pandas as pd
import numpy as np
import altair as alt
import streamlit as st

# OpenAI客户端初始化
api_key = "sk-6UQtuvIdWjBqLaMBBcFb0f36555d452c8489E9EbC0Ff5a7d"
api_base = "http://maas-api.cn-huabei-1.xf-yun.com/v1"
MODEL_ID = "xop3qwen1b7"
client = openai.OpenAI(api_key=api_key, base_url=api_base)


def ask_ai(messages, json_type=True, model_id=MODEL_ID):
    json_messages = [{"role": "user", "content": messages}]

    if json_type:
        extra_body = {
            "response_format": {"type": "json_object"},
            "search_disable": True
        }
    else:
        extra_body = {}

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=json_messages,
            extra_body=extra_body
        )

        message = response.choices[0].message.content

        if json_type:
            message = json.loads(message)

        return message
    except Exception as e:
        st.error(f"AI API调用失败: {e}")
        if json_type:
            return {}
        else:
            return "无法获取AI解释，请检查API配置。"


def ai_explain(task, method, ds_name, highlights):
    prompt = f"""
你是数据科学助教。请用中文简要解读下面的模型结果，并给出3-5条面向管理者的可执行建议（使用•项目符号，不要输出代码）。
任务：{task}；方法：{method}；数据集：{ds_name}
关键结果：{highlights}
请先用1-2句话说明结果意味着什么，再给出建议；尽量避免术语，聚焦业务含义。
"""
    # 文本建议 → 不使用 JSON mode
    return ask_ai(prompt, json_type=False)


def create_sample_data():
    """创建示例数据用于演示"""
    np.random.seed(42)  # 固定随机种子以获得可重复结果
    n_samples = 200

    # 创建更有区分度的数据
    # 特征1和2用于区分类别
    X1 = np.random.normal(2, 1, (n_samples // 2, 2))
    X2 = np.random.normal(-2, 1, (n_samples // 2, 2))

    # 组合特征
    X_top = np.hstack([X1, np.random.normal(0, 1, (n_samples // 2, 2))])
    X_bottom = np.hstack([X2, np.random.normal(0, 1, (n_samples // 2, 2))])

    X = np.vstack([X_top, X_bottom])

    # 目标变量 (2个类别，更有区分度)
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

    feature_names = ['特征1', '特征2', '特征3', '特征4']
    target_names = ['类别A', '类别B']

    return X, y, feature_names, target_names


def manual_train_test_split(X, y, test_size=0.3):
    """手动实现训练测试分割"""
    n_samples = len(X)
    n_test = int(n_samples * test_size)

    # 随机打乱索引
    indices = np.random.permutation(n_samples)

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test


def calculate_accuracy(y_true, y_pred):
    """手动计算准确率"""
    correct = np.sum(y_true == y_pred)
    return correct / len(y_true)


def simple_knn_predict(X_train, y_train, X_test, k=3):
    """简化的KNN预测"""
    y_pred = []
    for test_point in X_test:
        # 计算距离
        distances = np.sqrt(np.sum((X_train - test_point) ** 2, axis=1))
        # 获取最近的k个邻居
        nearest_indices = np.argsort(distances)[:k]
        nearest_labels = y_train[nearest_indices]
        # 多数投票
        pred = np.bincount(nearest_labels).argmax()
        y_pred.append(pred)
    return np.array(y_pred)


def simple_decision_tree_predict(X_train, y_train, X_test):
    """基于简单规则的决策树预测"""
    # 使用第一个特征的简单阈值规则
    feature_idx = 0
    threshold = np.median(X_train[:, feature_idx])

    y_pred = []
    for test_point in X_test:
        if test_point[feature_idx] > threshold:
            # 基于训练数据中大于阈值的样本的多数类别
            mask = X_train[:, feature_idx] > threshold
            if len(y_train[mask]) > 0:
                pred = np.bincount(y_train[mask]).argmax()
            else:
                pred = 0
        else:
            # 基于训练数据中小于等于阈值的样本的多数类别
            mask = X_train[:, feature_idx] <= threshold
            if len(y_train[mask]) > 0:
                pred = np.bincount(y_train[mask]).argmax()
            else:
                pred = 1
        y_pred.append(pred)

    return np.array(y_pred)


def create_confusion_matrix(y_true, y_pred, class_names):
    """手动创建混淆矩阵"""
    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=int)

    class_to_idx = {name: i for i, name in enumerate(class_names)}

    for true, pred in zip(y_true, y_pred):
        cm[true, pred] += 1

    return cm


def train_and_evaluate_model(task, method, X, y, target_names, test_size=0.3):
    """训练和评估模型"""
    if task == "分类":
        # 手动分割数据
        X_train, X_test, y_train, y_test = manual_train_test_split(X, y, test_size)

        st.write(f"训练集大小: {len(X_train)} 样本")
        st.write(f"测试集大小: {len(X_test)} 样本")

        # 模型预测
        if method == "DecisionTree":
            y_pred = simple_decision_tree_predict(X_train, y_train, X_test)
        elif method == "KNN":
            y_pred = simple_knn_predict(X_train, y_train, X_test, k=3)
        else:
            st.error(f"不支持的算法: {method}")
            return ""

        # 计算准确率
        accuracy = calculate_accuracy(y_test, y_pred)

        # 显示准确率
        col1, col2 = st.columns(2)
        with col1:
            st.metric("模型准确率", f"{accuracy:.3f}")
        with col2:
            st.metric("错误率", f"{1 - accuracy:.3f}")

        # 创建混淆矩阵
        cm = create_confusion_matrix(y_test, y_pred, range(len(target_names)))

        # 创建混淆矩阵DataFrame
        cm_df = pd.DataFrame(
            cm,
            index=[f"真实_{name}" for name in target_names],
            columns=[f"预测_{name}" for name in target_names]
        )

        st.subheader("混淆矩阵")
        st.dataframe(cm_df, use_container_width=True)

        # 创建热力图
        cm_long = cm_df.reset_index().melt(id_vars="index")
        cm_long.columns = ['真实类别', '预测类别', '数量']

        heatmap = alt.Chart(cm_long).mark_rect().encode(
            x=alt.X('预测类别:O', title='预测类别'),
            y=alt.Y('真实类别:O', title='真实类别'),
            color=alt.Color('数量:Q', title='样本数量', scale=alt.Scale(scheme='blues'))
        ).properties(
            width=400,
            height=400,
            title='混淆矩阵热力图'
        )

        # 添加文本标签
        text = heatmap.mark_text(baseline='middle').encode(
            text='数量:Q',
            color=alt.condition(
                alt.datum.数量 > np.max(cm) / 2,
                alt.value('white'),
                alt.value('black')
            )
        )

        st.altair_chart(heatmap + text, use_container_width=True)

        # 计算其他指标
        precision = cm[1, 1] / (cm[0, 1] + cm[1, 1]) if (cm[0, 1] + cm[1, 1]) > 0 else 0
        recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        highlights = f"准确率={accuracy:.3f}；精确率={precision:.3f}；召回率={recall:.3f}；F1分数={f1:.3f}；混淆矩阵显示类别区分效果。"
        return highlights

    return ""


def main():
    st.set_page_config(page_title="机器学习模型演示", page_icon="🤖", layout="wide")

    st.title("🤖 机器学习模型演示与AI解读")
    st.markdown("---")

    # 侧边栏配置
    with st.sidebar:
        st.header("模型配置")
        task = st.selectbox("任务类型", ["分类"])
        method = st.selectbox("算法", ["DecisionTree", "KNN"])
        test_size = st.slider("测试集比例", 0.1, 0.5, 0.3, 0.05)

        st.header("关于")
        st.info("这是一个演示应用，展示简单的机器学习模型和AI解读功能。")

    # 创建示例数据
    X, y, feature_names, target_names = create_sample_data()

    # 数据概览
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总样本数", len(X))
    with col2:
        st.metric("特征数", len(feature_names))
    with col3:
        st.metric("类别数", len(target_names))

    # 数据预览
    with st.expander("数据预览"):
        data_df = pd.DataFrame(X, columns=feature_names)
        data_df['目标类别'] = [target_names[i] for i in y]
        st.dataframe(data_df.head(10), use_container_width=True)

        # 数据分布可视化
        st.subheader("数据分布")
        dist_df = pd.DataFrame({
            '特征1': X[:, 0],
            '特征2': X[:, 1],
            '类别': [target_names[i] for i in y]
        })

        scatter = alt.Chart(dist_df).mark_circle(size=60).encode(
            x='特征1:Q',
            y='特征2:Q',
            color='类别:N',
            tooltip=['特征1', '特征2', '类别']
        ).properties(
            width=600,
            height=400,
            title='特征1 vs 特征2 散点图'
        )
        st.altair_chart(scatter, use_container_width=True)

    st.markdown("---")

    # 模型训练和评估
    st.header("模型训练与评估")

    if st.button("开始训练模型", type="primary"):
        with st.spinner("训练模型中..."):
            highlights = train_and_evaluate_model(
                task, method, X, y, target_names, test_size
            )

        st.markdown("---")

        # AI解释
        st.header("🤖 AI解读与管理建议")
        with st.spinner("AI正在分析结果..."):
            ds_name = "人工生成的示例数据集"
            ai_text = ai_explain(task, method, ds_name, highlights)

        st.success("AI分析完成！")
        st.write(ai_text)


if __name__ == "__main__":
    main()
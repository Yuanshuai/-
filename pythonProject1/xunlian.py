import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ---------------------- 1. 加载数据 ----------------------
data = pd.read_csv("gesture_data.csv")
X = data.iloc[:, :-2].values  # 特征：21个关键点×3坐标（63维）
y = data["label"].values  # 标签：0/1/2

# 标签独热编码（适配分类任务）
y_onehot = to_categorical(y, num_classes=3)

# 划分训练集（80%）和测试集（20%）
X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42, stratify=y
)

# ---------------------- 2. 构建深度学习模型 ----------------------
model = Sequential([
    # 输入层：63维特征（21关键点×x/y/z）
    Dense(128, activation="relu", input_shape=(63,)),
    BatchNormalization(),  # 加速训练，提高稳定性
    Dropout(0.3),  # 防止过拟合

    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.2),

    Dense(32, activation="relu"),
    BatchNormalization(),

    # 输出层：3个手势类别（softmax输出概率）
    Dense(3, activation="softmax")
])

# 编译模型
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()  # 打印模型结构

# ---------------------- 3. 训练模型 ----------------------
# 早停策略：防止过拟合（验证集准确率不再提升时停止）
early_stopping = EarlyStopping(
    monitor="val_accuracy",
    patience=15,  # 15轮无提升则停止
    restore_best_weights=True
)

# 保存最优模型
checkpoint = ModelCheckpoint(
    "best_gesture_model.h5",
    monitor="val_accuracy",
    save_best_only=True
)

# 训练
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.1,  # 从训练集中划分10%作为验证集
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

# ---------------------- 4. 评估模型 ----------------------
# 在测试集上评估
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n测试集准确率：{accuracy:.4f}")

# 预测结果
y_pred = model.predict(X_test)
y_pred_label = np.argmax(y_pred, axis=1)
y_true_label = np.argmax(y_test, axis=1)

# 分类报告
print("\n分类报告：")
print(classification_report(
    y_true_label, y_pred_label,
    target_names=["石头", "剪刀", "布"],
    digits=4
))

# 绘制训练曲线（准确率和损失）
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="训练准确率")
plt.plot(history.history["val_accuracy"], label="验证准确率")
plt.title("准确率曲线")
plt.xlabel("Epoch")
plt.ylabel("准确率")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="训练损失")
plt.plot(history.history["val_loss"], label="验证损失")
plt.title("损失曲线")
plt.xlabel("Epoch")
plt.ylabel("损失")
plt.legend()
plt.tight_layout()
plt.show()
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score, accuracy_score
import pandas as pd
import os
import numpy as np

taxonomy_labels = ["Correct", "Entity Error", "Numeric Error", "Opposite", "Over-Generalization", "Over-Specific", "Partial Evidence", "Tortured Phrase", "Other"]
binary_labels = ["Correct", "Incorrect"]
# --------------------------------------------- Performance ------------------------------------------
def bootstrap_ci(y_true, y_pred, selected_labels, n=1000, alpha=0.05, average='macro'):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    rng = np.random.default_rng(42)
    N = len(y_true)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, N, size=N)
        scores.append(f1_score(y_true[idx], y_pred[idx], labels=selected_labels, average=average))
    scores = np.array(scores)
    lo, hi = np.percentile(scores, [100*alpha/2, 100*(1-alpha/2)])
    return scores.mean(), lo, hi

def get_performance(df, method, simple, rag=True):
    selected_labels = binary_labels if simple else taxonomy_labels
    y_true = df["Category"].where(df["Category"] == "Correct", "Incorrect").tolist() if simple else df["Category"].tolist()
    if not rag:
        y_predict = df[f"{method}_prediction"].where(df["Category"] == "Correct", "Incorrect").tolist() if simple else df[f"{method}_prediction"].tolist()
    else:
        y_predict = df[f"{method}_r_prediction"].where(df["Category"] == "Correct", "Incorrect").tolist() if simple else df[f"{method}_r_prediction"].tolist()
    
    f1_each_cate = f1_score(y_true, y_predict, labels=selected_labels, average=None)
    f1_each_cate = ["%.2f"%f1 for f1 in f1_each_cate]
    mean, lo, hi = bootstrap_ci(y_true, y_predict, selected_labels)
    print(f'macro-F1 = {mean:.4f}  (95% CI: {lo:.4f}–{hi:.4f})')
    f1 = f1_score(y_true, y_predict, labels=selected_labels, average="micro", zero_division=0.0)
    dict_f1 = {}
    for i in range(len(selected_labels)):
        dict_f1[selected_labels[i]] = f1_each_cate[i]
    return f1, dict_f1



# --------------------------------------------- Visualization --------------------------------------

def output_matrix_taxonomy(df, model, instruct, folder, rag=True):
    y_true = df["Category"].tolist()
    if not rag:
        y_predict = df[f"{model}_prediction"].tolist() 
    else:
        y_predict = df[f"{model}_r_prediction"].tolist()
    matrix = confusion_matrix(y_true, y_predict, labels = taxonomy_labels, normalize="true")
    disp = ConfusionMatrixDisplay(confusion_matrix = matrix,
                              display_labels = taxonomy_labels)

    os.makedirs(os.path.dirname(folder) or ".", exist_ok=True)

    disp.plot(cmap='Blues', values_format='.2f')
    plt.title(f"{model} Confusion Matrix")
    plt.xticks(rotation=90)
    plt.xlabel(f"{model}_prediction")
    # plt.savefig(f"{folder}/{model}_{instruct}.png", bbox_inches='tight')
    plt.savefig(f"{folder}/{model}.png", bbox_inches='tight')
    plt.show()
    # print(matrix)

def output_matrix_binary(df, method, folder):
    y_true = df["Category"].where(df["Category"] == "Correct", "Incorrect").tolist()
    y_predict = df[f"{method}_prediction"].tolist()
    matrix = confusion_matrix(y_true, y_predict, labels=["Correct","Incorrect"], normalize="true")
    disp = ConfusionMatrixDisplay(confusion_matrix = matrix, display_labels=["Correct","Incorrect"])
    
    disp.plot(cmap='Blues', values_format='.2f')
    plt.title(f"{method} Confusion Matrix")
    plt.xticks(rotation=90)
    plt.xlabel(f"{method}_prediction")
    plt.savefig(f"{folder}/{method}_binary.png", bbox_inches='tight')
    plt.show()
    # print(matrix)

def analyze(file_name, output_folder, model, rag):
    df = pd.read_csv(file_name, sep="\t", encoding="utf-8")
    if f'{model}_prediction' and f'{model}_r_prediction' in df.columns:
        f1, detailed_f1 = get_performance(df, model, False, rag)
        print(f'{file_name}\t{model}:\nmicro-F1 score: {f1}\n F1 score for each category: \n{detailed_f1}\n')
        output_matrix_taxonomy(df, model, file_name[:-4] , output_folder, rag)


dict_models = {
         "Deepseek-chat": "deepseek-chat",
         "Deepseek-pro": "deepseek-v4-pro",
         "GPT-6.1-sol": "gpt-6.1-sol",
         "Claude-sonnet": "claude-sonnet-5-5",
         "Qwen-3.6": "qwen3.6-plus",
         "Qwen-3.6-35b": "qwen3.6-35b-a3b",
         "Qwen-3.5-9b": "Qwen/Qwen3.5-9B",
         "Qwen3-14b": "Qwen/Qwen3-14B",
         "Qwen-4-35b": "qwen4-35b-a3b",

    }
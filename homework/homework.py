# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
# - Renombre la columna "default payment next month" a "default"
# - Remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Descompone la matriz de entrada usando PCA. El PCA usa todas las componentes.
# - Estandariza la matriz de entrada.
# - Selecciona las K columnas mas relevantes de la matrix de entrada.
# - Ajusta una maquina de vectores de soporte (svm).
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#


# flake8: noqa: E501
"""Autograding script."""

import gzip
import json
import os
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.compose import ColumnTransformer


TRAIN_DATA_PATH = "files/input/train_data.csv.zip"
TEST_DATA_PATH = "files/input/test_data.csv.zip"

MODEL_FILENAME = "files/models/model.pkl.gz"
METRICS_FILENAME = "files/output/metrics.json"

GRADED_X_TRAIN_PATH = "files/grading/x_train.pkl"
GRADED_Y_TRAIN_PATH = "files/grading/y_train.pkl"
GRADED_X_TEST_PATH = "files/grading/x_test.pkl"
GRADED_Y_TEST_PATH = "files/grading/y_test.pkl"

os.makedirs("files/models", exist_ok=True)
os.makedirs("files/output", exist_ok=True)
os.makedirs("files/grading", exist_ok=True)


# 
# PASO 1: CARGA Y LIMPIEZA DE DATOS
# 
def load_data():
    """Carga los datasets de entrenamiento y prueba desde archivos CSV comprimidos."""
    df_train = pd.read_csv(TRAIN_DATA_PATH, index_col=0)
    df_test = pd.read_csv(TEST_DATA_PATH, index_col=0)
    return df_train, df_test


def clean_data(df):
    """Paso 1: Limpieza del dataset."""
    # Renombrar columna objetivo
    if "default payment next month" in df.columns:
        df = df.rename(columns={"default payment next month": "default"})

    # Quitar columna ID
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    # Eliminar registros con valores no disponibles (0 en educación o matrimonio)
    categorical_cols_to_clean = ['EDUCATION', 'MARRIAGE']
    for col in categorical_cols_to_clean:
        if 0 in df[col].unique():
            df = df[df[col] != 0].copy()

    # Agrupar valores >4 en EDUCATION como "others" (=4)
    df['EDUCATION'] = df['EDUCATION'].replace([5, 6], 4)

    return df


def data_cleaning():
    """Paso 1: Ejecuta la limpieza completa para ambos datasets."""
    df_train, df_test = load_data()
    return clean_data(df_train), clean_data(df_test)


# 
# PASO 2: DIVISIÓN DEL DATASET
# 
def data_splitting(df_train_cleaned, df_test_cleaned):
    """Paso 2: Divide los datasets en x_train, y_train, x_test, y_test."""

    target_col = 'default'

    x_train = df_train_cleaned.drop(columns=[target_col])
    y_train = df_train_cleaned[target_col]

    x_test = df_test_cleaned.drop(columns=[target_col])
    y_test = df_test_cleaned[target_col]

    # Guardar para calificación
    with open(GRADED_X_TRAIN_PATH, "wb") as file:
        pickle.dump(x_train, file)
    with open(GRADED_Y_TRAIN_PATH, "wb") as file:
        pickle.dump(y_train, file)
    with open(GRADED_X_TEST_PATH, "wb") as file:
        pickle.dump(x_test, file)
    with open(GRADED_Y_TEST_PATH, "wb") as file:
        pickle.dump(y_test, file)

    return x_train, y_train, x_test, y_test


# 
# PASO 3: CREACIÓN DEL PIPELINE
# 
def pipeline_creation(x_train):
    """Paso 3: Crea el pipeline de clasificación."""

    categorical_features = ['SEX', 'EDUCATION', 'MARRIAGE']
    numerical_features = x_train.columns.drop(categorical_features).tolist()

    # Preprocesamiento de variables
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
            ('std', StandardScaler(), numerical_features)
        ],
        remainder='passthrough',
        verbose_feature_names_out=False
    ).set_output(transform="pandas")

    # Pipeline completo
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('pca', PCA(random_state=42)),
        ('selector', SelectKBest(score_func=f_classif)),
        ('svm', SVC(random_state=42))
    ])

    return pipeline


# 
# PASO 4: OPTIMIZACIÓN DE HIPERPARÁMETROS
# 
def hyperparameter_optimization(pipeline, x_train, y_train):
    """Paso 4: Optimiza el pipeline con GridSearchCV."""

    param_grid = {
        'pca__n_components': [20, 21],
        'selector__k': [12],
        'svm__C': [1.0],
        'svm__gamma': [0.099],
    }

    cv_folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        scoring='balanced_accuracy',
        cv=cv_folds,
        verbose=1,
        n_jobs=-1
    )

    grid_search.fit(x_train, y_train)

    return grid_search


# 
# PASO 5: GUARDAR MODELO
# 
def save_model(best_model):
    """Paso 5: Guarda el modelo en formato gzip."""
    with gzip.open(MODEL_FILENAME, "wb") as file:
        pickle.dump(best_model, file)


# 
# PASOS 6 Y 7: MÉTRICAS Y MATRIZ DE CONFUSIÓN
# 
def calculate_metrics_and_confusion_matrix(best_model, x_train, y_train, x_test, y_test):
    """Paso 6 y 7: Calcula métricas y matrices de confusión."""

    results = []
    datasets = {'train': (x_train, y_train), 'test': (x_test, y_test)}

    for name, (X, y_true) in datasets.items():
        y_pred = best_model.predict(X)

        metric_data = {
            'type': 'metrics',
            'dataset': name,
            'precision': round(precision_score(y_true, y_pred, zero_division=0), 3),
            'balanced_accuracy': round(balanced_accuracy_score(y_true, y_pred), 3),
            'recall': round(recall_score(y_true, y_pred, zero_division=0), 3),
            'f1_score': round(f1_score(y_true, y_pred, zero_division=0), 3)
        }

        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()

        cm_data = {
            'type': 'cm_matrix',
            'dataset': name,
            'true_0': {"predicted_0": int(tn), "predicted_1": int(fp)},
            'true_1': {"predicted_0": int(fn), "predicted_1": int(tp)}
        }

        results.append((metric_data, cm_data))

    with open(METRICS_FILENAME, 'w', encoding='utf-8') as outfile:
        json.dump(results[0][0], outfile); outfile.write('\n')
        json.dump(results[1][0], outfile); outfile.write('\n')
        json.dump(results[0][1], outfile); outfile.write('\n')
        json.dump(results[1][1], outfile); outfile.write('\n')


# 
# PASO FINAL: EJECUTAR TODO
# 
def main():
    print("Iniciando la construcción del modelo...")

    print("Paso 1: limpieza")
    df_train_cleaned, df_test_cleaned = data_cleaning()

    print("Paso 2: división")
    x_train, y_train, x_test, y_test = data_splitting(df_train_cleaned, df_test_cleaned)

    print("Paso 3: pipeline")
    pipeline = pipeline_creation(x_train)

    print("Paso 4: grid search")
    grid_search = hyperparameter_optimization(pipeline, x_train, y_train)

    print("Paso 5: guardar modelo")
    save_model(grid_search)

    print("Paso 6 y 7: métricas y matriz de confusión")
    calculate_metrics_and_confusion_matrix(grid_search, x_train, y_train, x_test, y_test)


if __name__ == "__main__":
    main()

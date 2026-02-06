# =============================================================================
# PROJETO: MODELO PREDITIVO HÍBRIDO PARA DETECÇÃO DE SUBAVALIAÇÃO NO ITCMD
# ARQUIVO: pipeline_auditoria_final.py
# AUTOR: Handus Máximo Roriz
# DESCRIÇÃO: Pipeline completo de ETL, Treinamento, Validação e Geração de Artefatos.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
import warnings

# --- Bibliotecas de Machine Learning ---
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
# Modelos Lineares (Baseline)
from sklearn.linear_model import LinearRegression, LogisticRegression
# Modelos de Ensemble e Árvores
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, IsolationForest
from xgboost import XGBRegressor, XGBClassifier
# Redes Neurais
from sklearn.neural_network import MLPRegressor, MLPClassifier
# Detecção de Anomalias (Não Supervisionado)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
# Métricas de Avaliação
from sklearn.metrics import (r2_score, mean_absolute_error, roc_auc_score, 
                             f1_score, accuracy_score, recall_score, precision_score,
                             confusion_matrix, RocCurveDisplay)
from imblearn.over_sampling import SMOTE

# --- Configurações Globais ---
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
plt.style.use('seaborn-v0_8-whitegrid')

# === DEFINIÇÃO DE DIRETÓRIOS ===
# Ajuste a variável 'pasta_base' conforme o ambiente de execução
PASTA_BASE = r"C:\MBA" 
ARQUIVO_TREINO = os.path.join(PASTA_BASE, "DadosITCMD2023a2025.xlsx")
ARQUIVO_PILOTO = os.path.join(PASTA_BASE, "DadosITCMDPiloto.xlsx")

# =============================================================================
# 1. FUNÇÕES AUXILIARES DE PREPARAÇÃO
# =============================================================================

def limpar_nomes_colunas(df):
    """
    Padroniza os nomes das colunas: remove espaços, aspas e caracteres especiais.
    Essencial para evitar erros de Key Error em bases não higienizadas.
    """
    df.columns = df.columns.str.strip().str.replace('"', '').str.replace("'", "")
    return df

def preparar_dados(df_input, fit_encoders=False, encoders_dict=None):
    """
    Realiza o pré-processamento, feature engineering e encoding de variáveis categóricas.
    """
    df = df_input.copy()
    
    # 1. Tratamento de Tipos Numéricos
    cols_num = ['area_terreno', 'area_construcao', 'valor_declarado', 'valor_referencia']
    for col in cols_num:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            
    # 2. Feature Engineering: Cálculo do Valor Unitário (R$/m²)
    condicao_edificado = df['area_construcao'] > 0
    df['valor_m2'] = np.where(
        condicao_edificado,
        df['valor_declarado'] / df['area_construcao'].replace(0, 1),
        df['valor_declarado'] / df['area_terreno'].replace(0, 1)
    )
    df['tipo_calculo_m2'] = np.where(condicao_edificado, 1, 0)
    
    # 3. Criação dos Targets (Apenas se houver Valor de Referência disponível)
    if 'valor_referencia' in df.columns:
        # Target Regressão (Y1): Razão Declarado/Referência
        df['target_razao'] = df['valor_declarado'] / df['valor_referencia'].replace(0, 1)
        # Target Classificação (Y2): Regra de Negócio (< 0.70 = Risco)
        df['target_classe'] = np.where(df['target_razao'] < 0.70, 1, 0)

    # 4. Tratamento de Variáveis Categóricas (Resiliente a variações de nome)
    cols_cat_alvo = ['municipio', 'bairro', 'subtipo']
    encoders = encoders_dict if encoders_dict else {}
    
    for alvo in cols_cat_alvo:
        # Busca dinâmica da coluna (case insensitive)
        col_real = next((c for c in df.columns if c.lower() == alvo), None)
        
        # Fallback específico para variações comuns de 'subtipo'
        if not col_real and alvo == 'subtipo':
            col_real = next((c for c in df.columns if c.lower() in ['tipo', 'ds_subtipo', 'tipo_imovel']), None)

        if col_real:
            df[col_real] = df[col_real].astype(str).str.upper().str.strip()
            
            if fit_encoders:
                le = LabelEncoder()
                df[alvo] = le.fit_transform(df[col_real])
                encoders[alvo] = le
            else:
                le = encoders.get(alvo)
                if le:
                    # Tratamento para classes não vistas no treino (Unseen Labels)
                    df[col_real] = df[col_real].map(lambda s: s if s in le.classes_ else 'OUTROS')
                    if 'OUTROS' not in le.classes_:
                        import bisect
                        le.classes_ = np.append(le.classes_, 'OUTROS')
                        le.classes_.sort()
                    df[alvo] = le.transform(df[col_real])
        else:
            # Cria coluna dummy caso a variável não exista
            df[alvo] = 0 
                
    return df, encoders

# =============================================================================
# 2. CARREGAMENTO E ANÁLISE EXPLORATÓRIA INICIAL (EDA)
# =============================================================================
print("--- [Fase 1] Carregamento e Higienização ---")

try:
    df_full = pd.read_excel(ARQUIVO_TREINO)
    df_full = limpar_nomes_colunas(df_full)
    print(f"Colunas processadas: {df_full.columns.tolist()}")
    
    # Conversão explícita para garantir operações matemáticas
    df_full['valor_referencia'] = pd.to_numeric(df_full['valor_referencia'], errors='coerce').fillna(1)
    df_full['valor_declarado'] = pd.to_numeric(df_full['valor_declarado'], errors='coerce').fillna(0)
    
    # Recálculo global da razão para uso estatístico
    df_full['target_razao'] = df_full['valor_declarado'] / df_full['valor_referencia'].replace(0, 1)
    df_full['classe_rotulo'] = np.where(df_full['target_razao'] < 0.7, 'Alto Risco', 'Regular')
    
    # --- GERAÇÃO: TABELA 1 (Distribuição das Classes) ---
    print("\n>>> Tabela 1: Distribuição das Classes <<<")
    tab_dist = df_full['classe_rotulo'].value_counts().to_frame(name='Qtd')
    tab_dist['Percentual (%)'] = (df_full['classe_rotulo'].value_counts(normalize=True) * 100).round(2)
    print(tab_dist)

    # --- GERAÇÃO: FIGURA 1 (Histograma Logarítmico) ---
    print("Gerando Figura 1...")
    df_viz = df_full[(df_full['target_razao'] >= 0.01) & (df_full['target_razao'] <= 1.5)].copy()
    dados_percentual = df_viz['target_razao'] * 100
    
    plt.figure(figsize=(10, 6))
    n, bins, patches = plt.hist(dados_percentual, bins=60, color='#4c72b0', 
                                edgecolor='black', linewidth=0.5, log=True, alpha=0.7)
    plt.axvline(x=70, color='#c44e52', linestyle='--', linewidth=2.5, label='Corte Auditoria (70%)')
    
    # Destaque visual da zona de risco
    for patch, bin_left in zip(patches, bins[:-1]):
        if bin_left < 70:
            patch.set_facecolor('#d65f5f')
            patch.set_alpha(0.8)
            
    plt.xlabel('Razão: Valor Declarado / Referência (%)', fontweight='bold')
    plt.ylabel('Frequência (Escala Logarítmica)', fontweight='bold')
    plt.title('Figura 1. Distribuição de Frequência (Escala Log)', fontweight='bold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PASTA_BASE, 'Figura1_Distribuicao_Log.png'), dpi=300)
    plt.close()

    # --- PREPARAÇÃO DOS DADOS PARA MODELAGEM ---
    print("Preparando datasets de treino e teste...")
    df_proc, encoders = preparar_dados(df_full, fit_encoders=True)
    features = ['municipio', 'bairro', 'subtipo', 'area_terreno', 'area_construcao', 'valor_m2', 'tipo_calculo_m2']
    
    X = df_proc[features]
    y_reg = df_proc['target_razao']  # Target Y1
    y_clf = df_proc['target_classe'] # Target Y2
    
    # Divisão Hold-out (70/30) estratificada
    X_train_raw, X_test_raw, y_train_r, y_test_r, y_train_c, y_test_c = train_test_split(
        X, y_reg, y_clf, test_size=0.3, random_state=42, stratify=y_clf
    )
    
    # Padronização (Z-Score)
    scaler = StandardScaler()
    X_train = pd.DataFrame(scaler.fit_transform(X_train_raw), columns=features, index=X_train_raw.index)
    X_test = pd.DataFrame(scaler.transform(X_test_raw), columns=features, index=X_test_raw.index)
    
    # Balanceamento de Classes (SMOTE) - Apenas nos dados de treino
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_c_bal = smote.fit_resample(X_train, y_train_c)
    
except Exception as e:
    print(f"ERRO CRÍTICO na fase de preparação: {e}")
    raise

# =============================================================================
# 3. TREINAMENTO DE MODELOS E CÁLCULO DE MÉTRICAS (SUPERVISIONADO)
# =============================================================================
print("\n--- [Fase 2] Treinamento e Avaliação (Benchmarking) ---")

# Definição dos Modelos de Regressão
models_reg = {
    "Baseline (Linear)": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, n_jobs=-1, random_state=42),
    "MLP": MLPRegressor(hidden_layer_sizes=(100,50), max_iter=300, random_state=42)
}

# Definição dos Modelos de Classificação
models_clf = {
    "Baseline (Logit)": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=100, n_jobs=-1, random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(100,50), max_iter=300, random_state=42)
}

# Loop de Treinamento e Teste - Regressão
res_reg = {}
for name, model in models_reg.items():
    model.fit(X_train, y_train_r)
    y_pred = model.predict(X_test)
    res_reg[name] = {
        'R2': r2_score(y_test_r, y_pred),
        'MAE': mean_absolute_error(y_test_r, y_pred)
    }

# Loop de Treinamento e Teste - Classificação
res_clf = {}
for name, model in models_clf.items():
    model.fit(X_train_bal, y_train_c_bal)
    y_pred = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    res_clf[name] = {
        'AUC': roc_auc_score(y_test_c, probs),
        'F1': f1_score(y_test_c, y_pred),
        'Acurácia': accuracy_score(y_test_c, y_pred),
        'Recall': recall_score(y_test_c, y_pred),
        'Precisão': precision_score(y_test_c, y_pred)
    }

# --- GERAÇÃO: TABELA 7 (Métricas Detalhadas - Baseline vs RF) ---
print("\n>>> Tabela 7: Métricas Detalhadas do Teste <<<")
metricas_rf = {**res_clf['Random Forest'], **res_reg['Random Forest']}
metricas_base = {**res_clf['Baseline (Logit)'], **res_reg['Baseline (Linear)']}
df_tab7 = pd.DataFrame([metricas_base, metricas_rf], index=['Baseline', 'Random Forest'])
print(df_tab7[['R2', 'MAE', 'AUC', 'F1', 'Acurácia', 'Recall']])

# --- GERAÇÃO: TABELA 8 (Benchmarking Comparativo) ---
print("\n>>> Tabela 8: Comparativo Geral <<<")
tabela8 = pd.DataFrame({
    'Random Forest': [res_clf['Random Forest']['AUC'], res_reg['Random Forest']['R2']],
    'XGBoost': [res_clf['XGBoost']['AUC'], res_reg['XGBoost']['R2']],
    'MLP': [res_clf['MLP']['AUC'], res_reg['MLP']['R2']],
    'Baseline': [res_clf['Baseline (Logit)']['AUC'], res_reg['Baseline (Linear)']['R2']]
}, index=['AUC-ROC (Risco)', 'R2 (Valor)'])
print(tabela8.T)

# --- GERAÇÃO: FIGURAS 3 e 4 (Matriz de Confusão e ROC) ---
print("Gerando Figuras 3 e 4...")
rf_best = models_clf['Random Forest']
y_pred_rf = rf_best.predict(X_test)

# Figura 3: Matriz de Confusão
plt.figure(figsize=(7, 6))
sns.heatmap(confusion_matrix(y_test_c, y_pred_rf), annot=True, fmt='d', cmap='Blues')
plt.title('Figura 3. Matriz de Confusão (Random Forest)')
plt.savefig(os.path.join(PASTA_BASE, 'Figura3_MatrizConfusao.png'), dpi=300)
plt.close()

# Figura 4: Curva ROC
plt.figure(figsize=(7, 6))
RocCurveDisplay.from_estimator(rf_best, X_test, y_test_c)
plt.title('Figura 4. Curva ROC (Random Forest)')
plt.plot([0, 1], [0, 1], 'r--') # Linha de aleatoriedade
plt.savefig(os.path.join(PASTA_BASE, 'Figura4_CurvaROC.png'), dpi=300)
plt.close()

# =============================================================================
# 4. MÓDULO NÃO SUPERVISIONADO (ANOMALIAS)
# =============================================================================
print("\n--- [Fase 3] Detecção de Anomalias (Ensemble) ---")

# Treinamento dos detectores
iso = IsolationForest(contamination=0.05, random_state=42).fit(X_train)
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True).fit(X_train)
svm = OneClassSVM(nu=0.05).fit(X_train)

# Consenso do Ensemble (Voto Majoritário)
X_viz = X_train.copy()
p1 = iso.predict(X_train)
p2 = lof.predict(X_train)
# Considera anomalia se pelo menos um modelo forte indicar (-1)
X_viz['anomalia'] = ((p1==-1).astype(int) + (p2==-1).astype(int)) >= 1

# --- GERAÇÃO: FIGURA 2 (Dispersão de Anomalias) ---
plt.figure(figsize=(10, 6))
sns.scatterplot(data=X_viz, x='valor_m2', y='area_construcao', 
                hue='anomalia', palette={0:'blue', 1:'red'}, alpha=0.6)
plt.title('Figura 2. Dispersão de Anomalias (Treino)')
plt.savefig(os.path.join(PASTA_BASE, 'Figura2_Anomalias.png'), dpi=300)
plt.close()

# --- GERAÇÃO: TABELA 3 (Casos de Elisão Sofisticada) ---
print("\n>>> Tabela 3: Casos de Elisão Sofisticada Detectados <<<")

# Processamento da base completa para varredura
X_full_scaled = pd.DataFrame(scaler.transform(df_proc[features]), columns=features, index=df_proc.index)

# Detecção no dataset completo
p1_all = iso.predict(X_full_scaled)
p2_all = lof.predict(X_full_scaled)
df_full['anomalia_detectada'] = np.where(((p1_all==-1).astype(int) + (p2_all==-1).astype(int)) >= 1, 1, 0)

# Filtro de Segmentação: Alto Valor + Risco Moderado/Alto + Anomalia
media_val = df_full['valor_referencia'].mean()
casos_sofisticados = df_full[
    (df_full['target_razao'] >= 0.70) & (df_full['target_razao'] <= 0.90) & 
    (df_full['anomalia_detectada'] == 1) & (df_full['valor_referencia'] > media_val)
].copy()

if not casos_sofisticados.empty:
    cols_show = ['valor_referencia', 'valor_declarado', 'target_razao']
    cols_originais = [c for c in df_full.columns if c.lower() in ['bairro', 'subtipo', 'municipio']]
    print(casos_sofisticados[cols_originais + cols_show].sort_values(by='valor_referencia', ascending=False).head(5))
    casos_sofisticados.to_excel(os.path.join(PASTA_BASE, "Tabela_Elisao_Sofisticada.xlsx"))
else:
    print("Nenhum caso sofisticado encontrado com os parâmetros atuais.")

# =============================================================================
# 5. EXPLICABILIDADE (SHAP) E AUDITORIA DE NOVOS DADOS
# =============================================================================
print("\n--- [Fase 4] Explicabilidade e Piloto ---")

explainer = shap.TreeExplainer(models_reg["Random Forest"])
X_shap = X_test.sample(min(500, len(X_test)), random_state=42)
shap_values = explainer.shap_values(X_shap)

# --- GERAÇÃO: FIGURA 5 (Ranking de Importância - Barras) ---
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_shap, plot_type="bar", show=False)
plt.title('Figura 5. Ranking de Importância Global das Variáveis')
plt.tight_layout()
plt.savefig(os.path.join(PASTA_BASE, 'Figura5_SHAP_Importance.png'), bbox_inches='tight', dpi=300)
plt.close()

# --- GERAÇÃO: FIGURA 6 (Impacto Direcional - Beeswarm) ---
plt.figure()
shap.summary_plot(shap_values, X_shap, show=False)
plt.savefig(os.path.join(PASTA_BASE, 'Figura6_SHAP_Impacto.png'), bbox_inches='tight', dpi=300)
plt.close()

# --- PROJETO PILOTO (AUDITORIA FINAL) ---
try:
    if os.path.exists(ARQUIVO_PILOTO):
        df_piloto = pd.read_excel(ARQUIVO_PILOTO)
        df_piloto = limpar_nomes_colunas(df_piloto)
        
        # Prepara dados novos usando os encoders treinados
        df_p_proc, _ = preparar_dados(df_piloto, fit_encoders=False, encoders_dict=encoders)
        X_p = pd.DataFrame(scaler.transform(df_p_proc[features]), columns=features, index=df_p_proc.index)
        
        # Gera Scores
        df_piloto['Risco_Prob'] = models_clf["Random Forest"].predict_proba(X_p)[:, 1]
        df_piloto['Valor_Predito_ML'] = models_reg["Random Forest"].predict(X_p) * df_piloto['valor_referencia']
        
        # Regra de Auditoria
        df_piloto['Recomendacao_Auditoria'] = np.where(df_piloto['Risco_Prob'] > 0.5, 'SIM', 'NÃO')
        
        arquivo_saida = os.path.join(PASTA_BASE, "Resultado_Auditoria_Final.xlsx")
        df_piloto.to_excel(arquivo_saida, index=False)
        print(f"Sucesso: Arquivo de auditoria gerado em '{arquivo_saida}'.")
    else:
        print("Aviso: Arquivo piloto não encontrado. Pule esta etapa.")
except Exception as e:
    print(f"Erro no processamento do piloto: {e}")

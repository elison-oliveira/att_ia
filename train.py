import pandas as pd
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from openai import OpenAI

# ==========================================
# 2. Treinar o Modelo (Python / Jupyter)
# ==========================================
print("Carregando e treinando o modelo...")
df = pd.read_csv("creditcard.csv")

# A variável alvo neste dataset se chama 'Class'
X = df.drop("Class", axis=1)
y = df["Class"]

# stratify=y garante que fraudes fiquem bem distribuídas no treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# n_estimators=50 e n_jobs=-1 para treinar rápido. class_weight para focar nas fraudes.
model = RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print("AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))


# ==========================================
# 3. Criar as Ferramentas do Agente
# ==========================================
def prever_modelo(dados) -> str:
    """Recebe dados do usuário, processa com o modelo, retorna previsão com blindagem."""
    # 1. Blindagem: Se o LLM mandar string em vez de dicionário
    if isinstance(dados, str):
        try:
            dados = json.loads(dados)
        except json.JSONDecodeError:
            pass # Segue em frente, vamos lidar com isso abaixo

    # 2. Transforma em DataFrame
    # Se os dados vierem vazios, criamos um dicionário vazio
    if not isinstance(dados, dict):
        dados = {}
    entrada = pd.DataFrame([dados])
    
    # 3. Blindagem de Colunas (Resolve o ValueError e o UserWarning)
    # Garante que a entrada tenha as exatas 30 colunas do treino, na ordem certa
    if hasattr(model, 'feature_names_in_'):
        colunas_esperadas = model.feature_names_in_
        for col in colunas_esperadas:
            if col not in entrada.columns:
                # Se o LLM "esquecer" alguma feature, preenchemos com 0.0 para não quebrar
                entrada[col] = 0.0 
        
        # Reordena o DataFrame para casar com o modelo
        entrada = entrada[colunas_esperadas]

    try:
        proba = model.predict_proba(entrada)[0][1]
        return f"Probabilidade: {proba:.1%}"
    except Exception as e:
        return f"Erro interno na inferência ML: {str(e)}"
def buscar_contexto(query: str) -> str:
    """Busca informação complementar para enriquecer a resposta."""
    regras = {
        "ALTO": "Risco Alto: Bloquear o cartão preventivamente e enviar para auditoria humana.",
        "MEDIO": "Risco Médio: Aprovar, mas enviar SMS para o cliente confirmar a transação.",
        "BAIXO": "Risco Baixo: Aprovar a transação silenciosamente."
    }
    
    for nivel, acao in regras.items():
        if nivel in query.upper():
            return acao
    return "Nenhuma regra específica encontrada. Sugerir análise manual."

# ==========================================
# 4. Montar o Agente com Loop ReAct
# ==========================================
client = OpenAI() 

tools = [
    {
        "type": "function", 
        "function": {
            "name": "prever_modelo", 
            "description": "Qual transação financeira é fraudulenta com base no padrão de comportamento do portador?",
            "parameters": {
                "type": "object",
                "properties": {
                    "dados": {"type": "object", "description": "Dicionário com as features da transação"}
                },
                "required": ["dados"]
            }
        }
    },
    {
        "type": "function", 
        "function": {
            "name": "buscar_contexto", 
            "description": "Busca a ação de segurança (contexto) do banco com base no risco: ALTO, MEDIO ou BAIXO.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Nível de risco (ALTO, MEDIO ou BAIXO)"}
                },
                "required": ["query"]
            }
        }
    }
]

def executar_ferramenta(tool_call):
    """Função auxiliar para acionar o código Python a partir da escolha do LLM"""
    nome = tool_call.function.name
    try:
        args = json.loads(tool_call.function.arguments)
    except:
        args = {}
    
    if nome == "prever_modelo":
        # Se a chave 'dados' não existir, tenta usar o args inteiro
        dados_entrada = args.get("dados", args)
        return prever_modelo(dados_entrada)
        
    elif nome == "buscar_contexto":
        return buscar_contexto(args.get("query", "BAIXO")) # default seguro
        
    return "Ferramenta não reconhecida."

def agente(pergunta_usuario: str, max_steps: int = 5) -> str:
    messages = [
        {"role": "system", "content": """Você é um especialista em Prevenção a Fraude Bancária. 
        Sua missão:
        1. Use a ferramenta 'prever_modelo' para descobrir o risco da transação.
        2. Classifique o risco: BAIXO (<30%), MEDIO (30 a 70%) ou ALTO (>70%).
        3. Use a ferramenta 'buscar_contexto' para saber a política do banco para esse risco.
        4. OBRIGATÓRIO: Sua resposta final DEVE ser APENAS um objeto JSON válido, contendo as chaves: 'score_risco', 'classificacao', 'acao_recomendada' e 'justificativa'. Não inclua nenhum texto antes ou depois do JSON."""},
        {"role": "user", "content": pergunta_usuario}
    ]
    
    for _ in range(max_steps):
        resp = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools)
        msg = resp.choices[0].message
        
        if msg.tool_calls:
            tool_call = msg.tool_calls[0]
            resultado = executar_ferramenta(tool_call)
            
            messages.append(msg)
            messages.append({"role": "tool", "content": resultado, "tool_call_id": tool_call.id})
        else:
            return msg.content # Retorna o JSON final estruturado
            
    return '{"erro": "Limite de passos atingido."}'


# ==========================================
# 5. Testando o Sistema (Para gravar o vídeo)
# ==========================================
if __name__ == "__main__":
    # Uma fraude real extraída do dataset (linha 541)
    dados_teste = {"Time": 406.0, "V1": -2.312, "V2": 1.951, "V3": -1.609, "V4": 3.997, "V5": -0.522, "V6": -1.426, "V7": -2.537, "V8": 1.391, "V9": -2.770, "V10": -2.772, "V11": 3.202, "V12": -2.899, "V13": -0.595, "V14": -4.289, "V15": 0.389, "V16": -1.140, "V17": -2.830, "V18": -0.016, "V19": 0.416, "V20": 0.126, "V21": 0.517, "V22": -0.035, "V23": -0.465, "V24": 0.320, "V25": 0.044, "V26": 0.177, "V27": 0.261, "V28": -0.143, "Amount": 0.0}
    
    pergunta = f"Avalie os dados desta transação e me diga qual o risco e o que eu devo fazer: {json.dumps(dados_teste)}"
    
    print("\nProcessando a transação via Agente IA...\n")
    resposta_final = agente(pergunta)
    print("🤖 Resposta do Agente:\n", resposta_final)
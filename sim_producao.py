import numpy as np
from model_ensemble import UncertaintyClassifier, get_training_data

# 1. Treinamento do comitê
X_train, y_train = get_training_data()
ia_system = UncertaintyClassifier(n_models=5, entropy_threshold=0.45)
ia_system.fit(X_train, y_train)

# 2. Cenários simulados em produção
cenarios = {
    "Cliente Padrão (Conhecido)": np.array([[0.1, 0.2]]),
    "Cliente Fronteira (Ambíguo)": np.array([[0.5, 0.25]]),
    "Cliente Anômalo (Fora do Padrão/OOD)": np.array([[8.5, -6.0]]),
}

print("=" * 68)
print("SIMULAÇÃO DE MONITORAMENTO DE INCERTEZA EM PRODUÇÃO")
print("=" * 68)

for nome, amostra in cenarios.items():
    res = ia_system.predict_with_uncertainty(amostra)
    prob = res["mean_probs"][0]
    entropia = res["entropy"][0]
    epistemica = res["epistemic_uncertainty"][0]
    abster = res["abstain"][0]

    status = "ENVIAR PARA REVISÃO HUMANA" if abster else "DECISÃO AUTOMÁTICA"

    print(f"\nCenário: {nome}")
    print(f" -> Probabilidades [Classe 0, Classe 1]: [{prob[0]:.2f}, {prob[1]:.2f}]")
    print(f" -> Entropia Total: {entropia:.4f} | Divergência Epistêmica: {epistemica:.4f}")
    print(f" -> Ação do Sistema: {status}")
# À exécuter dans ton notebook, APRÈS l'entraînement final (la variable `model` doit être le bon modèle)
W = model.get_weights()
np.savez("weights.npz", *W)
print([w.shape for w in W])     # attendu : (n,64) (64,) (64,32) (32,) (32,6) (6,)

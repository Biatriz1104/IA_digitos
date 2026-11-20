"""
decisao.py - Etapa 9: tomada de decisao sob incerteza.

 1. probabilidades: a CNN termina em softmax -> P(c | x_t) de cada recorte;
 2. rastreamento entre quadros por IoU das caixas;
 3. fusao das ultimas k observacoes de cada rastro: media, voto majoritario e Bayes ingenuo;
 4. regra de Chow: anuncia c* se P(c* | .) >= 1 - lambda_r/lambda_e; senao, "?".

Limiar a partir da Tabela 3 (certo +1, rejeitar 0, errado -1). Como custo, somando 1 a tudo:
certo = 0, rejeitar = lambda_r = 1, errado = lambda_e = 2  ->  limiar = 1 - 1/2 = 0.5.
Esse e o limiar TEORICO: a softmax e superconfiante, entao o limiar pratico deve ser conferido
na validacao (calibrar_limiar.py).

Fusao bayesiana (observacoes condicionalmente independentes dada a classe):
    P(c | x_1:k)  ∝  P(c)^(1-k) * prod_t P(c | x_t)
com classes equiprovaveis vira o produto das posteriores (soma dos logs, para nao dar underflow).
Quadros consecutivos sao quase identicos, entao a independencia e falsa e a fusao fica
superconfiante: o produto de k copias quase iguais "eleva" a confianca a k.
"""
from collections import deque

import numpy as np

EPS = 1e-9
METODOS = ("bayes", "media", "voto")


def limiar_chow(lambda_r, lambda_e):
    return 1.0 - lambda_r / lambda_e


LIMIAR_TEORICO = limiar_chow(1.0, 2.0)      # 0.5 (Tabela 3)


def fundir_media(probs):
    return probs.mean(axis=0)


def fundir_voto(probs):
    """Distribuicao dos votos (argmax de cada quadro): a 'confianca' e a fracao de votos do vencedor."""
    votos = np.bincount(probs.argmax(axis=1), minlength=probs.shape[1]).astype(float)
    return votos / votos.sum()


def fundir_bayes(probs, prior=None):
    k, n = probs.shape
    prior = np.full(n, 1.0 / n) if prior is None else prior
    logp = (1 - k) * np.log(np.clip(prior, EPS, 1.0)) + np.log(np.clip(probs, EPS, 1.0)).sum(axis=0)
    logp -= logp.max()
    p = np.exp(logp)
    return p / p.sum()


FUSAO = {"media": fundir_media, "voto": fundir_voto, "bayes": fundir_bayes}


def fundir(probs, metodo):
    return FUSAO[metodo](np.asarray(probs, dtype=float))


def decidir(posterior, limiar):
    """Regra de Chow. Devolve (classe ou None, confianca)."""
    c = int(np.argmax(posterior))
    conf = float(posterior[c])
    return (c if conf >= limiar else None), conf


def iou(a, b):
    """Caixas (x, y, w, h)."""
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = min(ax1, bx1) - max(a[0], b[0])
    ih = min(ay1, by1) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def afinidade(a, b):
    """IoU, ou (se uma caixa contem a outra) um valor derivado da contencao: o digito sendo escrito
    cresce, e o IoU do 1o traco com o digito completo e baixo mesmo sendo o mesmo digito."""
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = min(ax1, bx1) - max(a[0], b[0])
    ih = min(ay1, by1) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    iou_ = inter / (a[2] * a[3] + b[2] * b[3] - inter)
    cont = inter / min(a[2] * a[3], b[2] * b[3])
    return max(iou_, 0.5 * cont if cont >= 0.7 else 0.0)


class Trilha:
    REINICIO_IOU = 0.5      # caixa mudou mais que isso entre quadros = digito ainda sendo escrito/mexendo

    def __init__(self, id_, caixa, probs, k):
        self.id = id_
        self.caixa = caixa
        self.historico = deque([np.asarray(probs, dtype=float)], maxlen=k)
        self.n_obs = 1          # quadros em que o rastro foi visto
        self.n_est = 1          # quadros SEGUIDOS com a caixa estavel (so esses entram na fusao)
        self.perdidos = 0

    def atualizar(self, caixa, probs):
        if iou(self.caixa, caixa) < self.REINICIO_IOU:
            self.historico.clear()          # descarta a evidencia do traco incompleto (o "1" do comeco)
            self.n_est = 0
        self.caixa = caixa
        self.historico.append(np.asarray(probs, dtype=float))
        self.n_obs += 1
        self.n_est += 1
        self.perdidos = 0

    def posterior(self, metodo):
        return fundir(np.stack(self.historico), metodo)

    def decisao(self, metodo, limiar):
        return decidir(self.posterior(metodo), limiar)


class Rastreador:
    def __init__(self, k=8, iou_min=0.3, perdidos_max=6, confirmar=4):
        self.k, self.iou_min = k, iou_min
        self.perdidos_max, self.confirmar = perdidos_max, confirmar
        self.trilhas, self._prox = [], 0

    def resetar(self):
        self.trilhas, self._prox = [], 0

    def atualizar(self, caixas, probs):
        """Associa deteccoes do quadro atual aos rastros (guloso por IoU), cria e encerra rastros."""
        pares = []
        for i, t in enumerate(self.trilhas):
            for j, c in enumerate(caixas):
                v = afinidade(t.caixa, c)
                if v >= self.iou_min:
                    pares.append((v, i, j))
        pares.sort(reverse=True)
        usadas_t, usadas_d = set(), set()
        for _, i, j in pares:
            if i in usadas_t or j in usadas_d:
                continue
            self.trilhas[i].atualizar(caixas[j], probs[j])
            usadas_t.add(i)
            usadas_d.add(j)
        for i, t in enumerate(self.trilhas):
            if i not in usadas_t:
                t.perdidos += 1
        for j, c in enumerate(caixas):
            if j not in usadas_d:
                self.trilhas.append(Trilha(self._prox, c, probs[j], self.k))
                self._prox += 1
        self.trilhas = [t for t in self.trilhas if t.perdidos <= self.perdidos_max]
        return self.trilhas

    def visiveis(self, perdidos_exibir=2):
        """Rastros com caixa ESTAVEL por >= `confirmar` quadros seguidos e ainda presentes: nao mostra
        digito sendo escrito nem fantasma."""
        return [t for t in self.trilhas if t.n_est >= self.confirmar and t.perdidos <= perdidos_exibir]

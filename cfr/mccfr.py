"""
MCCFR — Monte Carlo Counterfactual Regret Minimization

BUG CRÍTICO CORREGIDO:
─────────────────────────────────────────────────────────────────────────────
BUG-5  En el juego de 2 jugadores de suma cero, el jugador 0 MAXIMIZA la
       utilidad mientras que el jugador 1 la MINIMIZA.

       La versión original actualizaba los regrets de P1 con:
           self.regret[info_set][action] += p0 * regret
       donde regret = util[action] - node_util  (en perspectiva de P0).

       Esto es INCORRECTO: hace que P1 también intente maximizar la utilidad
       de P0, convergiendo ambos jugadores a la misma estrategia (la de P0)
       y destruyendo toda propiedad de Nash equilibrium.

       FIX: el regret de P1 debe negarse porque P1 quiere REDUCIR el valor
       de P0. Un movimiento que reduce la utilidad de P0 es bueno para P1
       → regret positivo para P1.
           self.regret[info_set][action] += p0 * (-regret)
─────────────────────────────────────────────────────────────────────────────
"""

import copy
from collections import defaultdict

from utils.information_set import InformationSetBuilder
from env.rules import evaluate_7


class MCCFR:

    def __init__(self, env_class):
        self.env_class = env_class
        self.iss = InformationSetBuilder()
        self.regret = defaultdict(lambda: defaultdict(float))
        self.strategy_sum = defaultdict(lambda: defaultdict(float))

    # -------------------------------------------------------------------------
    # ENTRY POINT
    # -------------------------------------------------------------------------
    def train_iteration(self):
        env = self.env_class()
        self._cfr(env, 1.0, 1.0)

    # -------------------------------------------------------------------------
    # CORE CFR  (siempre en perspectiva del jugador 0)
    # -------------------------------------------------------------------------
    def _cfr(self, env, p0: float, p1: float) -> float:
        """
        Retorna la utilidad esperada del nodo actual DESDE LA PERSPECTIVA
        DEL JUGADOR 0.  Esta convención debe mantenerse en toda la recursión.
        """
        state = env._get_state()

        if state["street"] == "showdown" or state.get("done", False):
            return self._terminal_utility(state)

        player = state["current_player"]
        info_set = self.iss.encode(state, player)
        actions = env.get_legal_actions()
        strategy = self._get_strategy(info_set, actions)

        node_util = 0.0
        util = {}

        for action in actions:
            env_copy = copy.deepcopy(env)
            next_state, reward, done, _ = env_copy.step(action)

            if done:
                util[action] = reward   # reward ya está en perspectiva P0
            else:
                util[action] = self._cfr(
                    env_copy,
                    p0 * (strategy[action] if player == 0 else 1.0),
                    p1 * (strategy[action] if player == 1 else 1.0),
                )

            node_util += strategy[action] * util[action]

        # -- Actualización de regrets ------------------------------------------
        for action in actions:
            # Regret counterfactual: cuánto mejor podría haber ido si
            # siempre hubiéramos elegido 'action' en este nodo.
            cf_regret = util[action] - node_util   # en perspectiva de P0

            if player == 0:
                # P0 maximiza → regret positivo = oportunidad perdida
                self.regret[info_set][action] += p1 * cf_regret
            else:
                # BUG-5 FIX: P1 minimiza utilidad de P0.
                # Un movimiento que REDUCE node_util es BUENO para P1
                # → negamos para que P1 acumule regret positivo en esos movimientos.
                self.regret[info_set][action] += p0 * (-cf_regret)

        # -- Acumulación de estrategia media -----------------------------------
        reach = p0 if player == 0 else p1
        for action in actions:
            self.strategy_sum[info_set][action] += reach * strategy[action]

        return node_util

    # -------------------------------------------------------------------------
    # REGRET MATCHING
    # -------------------------------------------------------------------------
    def _get_strategy(self, info_set: str, actions: list) -> dict:
        regrets = self.regret[info_set]
        positive = {a: max(regrets[a], 0.0) for a in actions}
        total = sum(positive.values())
        if total > 1e-9:
            return {a: positive[a] / total for a in actions}
        return {a: 1.0 / len(actions) for a in actions}

    # -------------------------------------------------------------------------
    # ESTRATEGIA MEDIA  (aproximación de Nash — usar para jugar)
    # -------------------------------------------------------------------------
    def get_average_strategy(self, info_set: str, actions: list) -> dict:
        strat = self.strategy_sum[info_set]
        total = sum(strat.get(a, 0.0) for a in actions)
        if total > 1e-9:
            return {a: strat.get(a, 0.0) / total for a in actions}
        return {a: 1.0 / len(actions) for a in actions}

    # -------------------------------------------------------------------------
    # TERMINAL UTILITY  (siempre en perspectiva de P0)
    # -------------------------------------------------------------------------
    def _terminal_utility(self, state: dict) -> float:
        hands = state["hands"]
        board = state["board"]

        if len(board) < 3:
            # No hay suficientes cartas para evaluar → empate técnico
            return 0.0

        h0 = evaluate_7(hands[0] + board)
        h1 = evaluate_7(hands[1] + board)

        if h0 > h1:
            return 1.0
        elif h1 > h0:
            return -1.0
        return 0.0

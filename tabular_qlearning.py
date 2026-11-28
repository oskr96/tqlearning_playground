# Clase que implementa el algoritmo de Q-learning tabular
# para el agente de pacman
import numpy as np
import time

class tabular_qlearning():
    # Constructor con atributos
    def __init__(self, env, random_state = 42):
        self.env = env
        self.q_table = {}
        # Valores por defecto de hiperparametros
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.1
        self.initial_epsilon = 0.1
        # Semilla inicial
        self.set_random_state(random_state)

    # Metodo que cambia la semilla del random state
    def set_random_state(self, random_state):
        self.agent_rng = np.random.default_rng(random_state)

    # Retornar el qvalue
    def get_qvalue(self, state, action):
        state_key = str(state.values())
        return self.q_table.get((state_key, action), 0)

    # Actualizar el qvalue usando la ecuacion de Q-learning
    def update_qvalue(self, state, action, reward, next_state):
        max_q_next = max([self.get_qvalue(next_state, a) for a in self.env.get_possible_actions()], default=0.0)
        state_key = str(state.values())
        # Ecuacion de actualizacion de Bellman
        self.q_table[(state_key, action)] = (1 - self.alpha) * self.get_qvalue(state, action) \
                                        + self.alpha * (reward + self.gamma * max_q_next)

    # Seleccionar la acción usando la política epsilon-greedy
    def select_action(self, state):
        # Obtener las acciones las acciones posibles para el estado actual
        legal_actions = self.env.get_possible_actions()
        if not legal_actions:
            return None
        # Explorar
        if self.agent_rng.random() < self.epsilon:
            return str(self.agent_rng.choice(legal_actions))
        
        # Explotar (seleccionar la mejor acción según los Q-values)
        q_values = [self.get_qvalue(state, a) for a in legal_actions]
        max_q = max(q_values)
        return str(self.agent_rng.choice([a for a, q in zip(legal_actions, q_values) if q == max_q]))

    # Retornar la Qtable
    def get_qtable(self):
        return self.q_table

    # Retornar el ambiente del agente
    def get_environment(self):
        return self.env.get_environment()

    # Correr entrenamiento 
    def run(self, num_episodes=1000, max_steps=200, alpha=0.1, gamma=0.9, epsilon=0.1, epsilon_min=0.05, verbose = True,
            progress_callback=None):
        # Inicializar parámetros
        self.alpha = alpha # tasa de aprendizaje
        self.gamma = gamma # factor de descuento
        self.epsilon = epsilon # probabilidad de exploración
        self.initial_epsilon = epsilon
        # restaurar el valor de epsilon al comienzo de cada entrenamiento
        self.epsilon = self.initial_epsilon
        # Calcular decaimiento por episodio para llegar a epsilon_min al final del entrenamiento
        if self.initial_epsilon > epsilon_min and num_episodes > 0:
            decay_rate = (epsilon_min / self.initial_epsilon) ** (1.0 / num_episodes)
        else:
            decay_rate = 1.0
        # Variables para estadisticas de entrenamiento
        success_count = 0
        failure_count = 0
        episode_rewards = []
        episode_steps = []
        episode_statuses = []
        # Iterar todos los episodios de entrenamiento
        for episode in range(num_episodes):
            self.env.reset_state()
            state = self.env.get_current_state()
            done = False
            # Aux
            hist_actions_reward = []
            steps = 0
            while not done and steps < max_steps:
                action = self.select_action(state)
                reward, next_state, done = self.env.execute_action(action)
                self.update_qvalue(state, action, reward, next_state)
                state = next_state
                # Aux
                hist_actions_reward.append((action, reward))
                # Incrementar el contador de pasos
                steps += 1

            if verbose:
                print(f"> Episode {episode + 1} end.", self.env.get_current_state()['position'], 
                        self.env.get_current_state()['status'], len(self.q_table), round(self.epsilon, 4))
            #actualizar contadores
            if self.env.get_current_state()['status'] == 'success':
                success_count += 1
            else:
                failure_count += 1
            # Guardar estadisticas del episodio
            episode_rewards.append(sum(r for a, r in hist_actions_reward))
            episode_steps.append(steps)
            episode_statuses.append(self.env.get_current_state()['status'])

            # Decaer epsilon gradualmente hacia la fase de explotacion
            self.epsilon = max(epsilon_min, self.epsilon * decay_rate)

            if progress_callback is not None:
                progress_callback(episode + 1, num_episodes)

        # Generar estadisticas finales del entrenamiento 
        total_episodes = success_count + failure_count
        stats = {
            "episodes": num_episodes,
            "successes": success_count,
            "failures": failure_count,
            "success_rate": (success_count / total_episodes) if total_episodes > 0 else 0.0,
            "final_epsilon": self.epsilon,
            "q_table_size": len(self.q_table),
            "episode_rewards": episode_rewards,
            "episode_steps": episode_steps,
            "episode_statuses": episode_statuses,
            "mean_reward": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
            "mean_steps": float(np.mean(episode_steps)) if episode_steps else 0.0,
        }
            
            #time.sleep(0.01)  # Pausa breve entre episodios para mejor visualización
        print(f"> Training completed. Successes: {success_count}, Failures: {failure_count}")
        print(f"> Final Q-table size: {len(self.q_table)}")
        print(f"> Success rate: {success_count / (success_count + failure_count) if (success_count + failure_count) > 0 else 0:.2f}")
        #print(f"> Actions history: {hist_actions_reward}")

        return stats
from pathlib import Path
import streamlit as st
from pacman_agent import pacman_agent
from tabular_qlearning import tabular_qlearning
import pandas as pd
import pickle
import time
import base64
import random
import psutil

# Implementacion de aplicacion para entrenar y visualizar comportamiento del agente
#---------------------------------
# > Configuraciones generales
# -------------------------------
st.set_page_config(page_title="RL final project", page_icon="🎮", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
ICONS_DIR = BASE_DIR / "icons"

# Mapa de iconos para el renderizado
ICON_MAP = {
    "P": {
        "N": ICONS_DIR / "p_north.svg",
        "S": ICONS_DIR / "p_south.svg",
        "E": ICONS_DIR / "p_east.svg",
        "W": ICONS_DIR / "p_west.svg"
    },
    "#": ICONS_DIR / "obstacle.svg",
    "D": ICONS_DIR / "p_destroyed.svg",
    "G": ICONS_DIR / "goal.svg",
    "S": ICONS_DIR / "p_victory.svg"
}

# Valores por defecto de los formularios
FORM_DEFAULTS = {
    "training": {
        "grid_rows": 8,
        "grid_cols": 8,
        "obstacles_number": 5,
        "num_episodes": 10000,
        "max_steps": 200,
        "random_state": 42,
        "alpha": 0.1,
        "gamma": 0.9,
        "epsilon": 0.1,
        "epsilon_min": 0.05,
        "initial_orientation": "rand",
        "state_mode": "egocentric",
        "predator_mode": True,
    },
    "simulation": {
        "step_delay": 0.5,
        "max_steps": 1000,
    },
}

# variables de estado para sesion
def initialize_session_state():
    defaults = {
        "trained": False,
        "training_config": None,
        "training_stats": None,
        "q_table": None,
        "simulation_env": None,
        "simulation_step": 0,
        "simulation_done": False,
        "simulation_reward": 0.0,
        "simulation_history": [],
        "simulation_random_state": None,
        "training_in_progress": False,
        "training_requested": False,
        "training_started_at": None,
        "training_elapsed_seconds": None
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

#---------------------------------
# > Sección de entrenamiento
# -------------------------------
def render_training_section():
    st.header("Training")

    d = FORM_DEFAULTS["training"]
    orientation_options = ["E", "N", "S", "W", "rand"]
    state_mode_options = ["full", "egocentric"]

    with st.form("training_form"):

        # Grid parameters
        c1, c2, c3 = st.columns(3)
        grid_rows = c1.number_input("Grid rows", min_value=1, value=d["grid_rows"])
        grid_cols = c2.number_input("Grid columns", min_value=1, value=d["grid_cols"])
        obstacles_number = c3.number_input("Obstacles", min_value=0, value=d["obstacles_number"])

        # Execution parameters
        c1, c2, c3 = st.columns(3)
        num_episodes = c1.number_input("Episodes", min_value=1, value=d["num_episodes"], step=100)
        max_steps = c2.number_input("Max steps", min_value=1, value=d["max_steps"], step=10)
        random_state = c3.number_input("Random state", min_value=0, value=d["random_state"])

        # Learning parameters
        c1, c2, c3 = st.columns(3)
        alpha = c1.number_input("Alpha", 0.0, 1.0, d["alpha"], 0.0001, format="%.4f")
        gamma = c2.number_input("Gamma", 0.0, 1.0, d["gamma"], 0.01)
        epsilon = c3.number_input("Epsilon", 0.0, 1.0, d["epsilon"], 0.01)

        c1, c2, c3 = st.columns(3)
        epsilon_min = c1.number_input("Min epsilon", 0.0, 1.0, d["epsilon_min"], 0.01)

        # Selectors
        c1, c2, c3 = st.columns(3)
        initial_orientation = c1.selectbox("Orientation", orientation_options,
                                           index=orientation_options.index(d["initial_orientation"]))
        state_mode = c2.selectbox("State mode", state_mode_options,
                                  index=state_mode_options.index(d["state_mode"]))
        predator_mode = c3.toggle("Predator mode", value=d["predator_mode"])

        train_button = st.form_submit_button(
            "Train agent",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.training_in_progress,
            on_click=begin_training
        )

    config = {
        "environment": {
            "grid_dim": (grid_rows, grid_cols),
            "obstacles_number": obstacles_number,
            "initial_orientation": initial_orientation,
            "random_state": random_state,
            "state_mode": state_mode,
            "predator_mode": predator_mode
        },
        "learning": {
            "num_episodes": num_episodes,
            "max_steps": max_steps,
            "alpha": alpha,
            "gamma": gamma,
            "epsilon": epsilon,
            "epsilon_min": epsilon_min,
            "verbose": False
        }
    }

    return train_button, config


# Entrenamiento del agente con los parametros recolectados del formulario

def format_elapsed_time(elapsed_seconds):
    elapsed = int(elapsed_seconds)
    hours, remainder = divmod(elapsed, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def train_agent(config, progress_callback=None):
    # Crear instacia de pacman
    try:
        pacman_obj = pacman_agent(grid_dim = config["environment"]["grid_dim"], 
                                    obstacles_number=config["environment"]["obstacles_number"],
                                    state_mode=config["environment"]["state_mode"], 
                                    predator_mode=config["environment"]["predator_mode"],
                                    initial_orientation=config["environment"]["initial_orientation"], 
                                    random_state=config["environment"]["random_state"])
    except Exception as e:
        st.error(f"Error creating Pacman agent: {e}")
        return

    # Crear instancia del algoritmo
    try:
        qlearning_obj = tabular_qlearning(env=pacman_obj, 
                                          random_state=config["environment"]["random_state"])
    except Exception as e:
        st.error(f"Error creating Q-learning agent: {e}")
        return

    # Ejcutar entrenamiento con el numero de pasos y de episodios especificados en la configuracion
    statistics_training = qlearning_obj.run(num_episodes=config["learning"]["num_episodes"],
                                            max_steps=config["learning"]["max_steps"],
                                            verbose=config["learning"]["verbose"],
                                            alpha=config["learning"]["alpha"],
                                            gamma=config["learning"]["gamma"],
                                            epsilon=config["learning"]["epsilon"], 
                                            epsilon_min=config["learning"]["epsilon_min"],
                                            progress_callback=progress_callback)

    st.session_state.trained = True
    st.session_state.training_stats = statistics_training
    st.session_state.training_config = config
    st.session_state.q_table = qlearning_obj.get_qtable()


# Construir reporte de entrenamiento tras la ejecución del agente
def render_training_report():
    st.header("Training report")
    stats = st.session_state.training_stats
    config = st.session_state.training_config

    # Parametros de entrenamiento
    st.subheader("Training configuration")
    c1, c2 = st.columns(2)

    for col, section, title in [
        (c1, "environment", "Environment parameters"),
        (c2, "learning", "Learning hyperparameters")
    ]:
        params = {
            k.replace("_", " ").title(): str(v)
            for k, v in config[section].items() if k != "verbose"
        }
        col.markdown(f"**{title}**")
        col.table(pd.DataFrame.from_dict(params, orient="index", columns=["Value"]))

    # Indicadores generales
    st.subheader("Training performance")

    metrics = {
        "Episodes": stats["episodes"],
        "Successes": stats["successes"],
        "Failures": stats["failures"],
        "Success rate": f'{stats["success_rate"]:.2%}',
        "Mean reward": f'{stats["mean_reward"]:.2f}',
        "Mean steps": f'{stats["mean_steps"]:.2f}',
        "Final epsilon": f'{stats["final_epsilon"]:.4f}',
        "Q-table size": f'{stats["q_table_size"]:,}'
    }

    for i, (label, value) in enumerate(metrics.items()):
        if i % 4 == 0:
            cols = st.columns(4)
        cols[i % 4].metric(label, value)

    # Resultados por episodio
    df = pd.DataFrame({
        "Reward": stats["episode_rewards"],
        "Steps": stats["episode_steps"],
        "Status": stats["episode_statuses"]
    })
    df.index = pd.RangeIndex(1, len(df) + 1, name="Episode")

    df["Mean reward"] = df["Reward"].rolling(50, min_periods=1).mean()
    df["Mean steps"] = df["Steps"].rolling(50, min_periods=1).mean()
    df["Success rate"] = df["Status"].eq("success").expanding().mean() * 100

    # Curvas de aprendizaje
    c1, c2 = st.columns(2)
    c1.subheader("Reward evolution")
    c1.line_chart(df[["Reward", "Mean reward"]])
    c2.subheader("Steps evolution")
    c2.line_chart(df[["Steps", "Mean steps"]])

    # Resultados y tasa de éxito
    c1, c2 = st.columns(2)
    c1.subheader("Episode outcomes")
    c1.bar_chart(df["Status"].value_counts())
    c2.subheader("Cumulative success rate (%)")
    c2.line_chart(df["Success rate"])

    # Exportar resultados del entrenamiento
    st.subheader("Export training results")

    c1, c2 = st.columns(2)

    c1.download_button("Export episode details", data=df.to_csv(index=True).encode("utf-8"),
        file_name="episode_details.csv", mime="text/csv", use_container_width=True)

    c2.download_button("Export Q-table", data=pickle.dumps(st.session_state.q_table), file_name="q_table.pkl",  
                       mime="application/octet-stream",  use_container_width=True)
    

#----------------------------------------------------------------------------------#
# Seccion de simulación
#----------------------------------------------------------------------------------#

# Reiniciar variables de estado de la simulacion
def reset_simulation():
    st.session_state.update({
        "simulation_env": None,
        "simulation_step": 0,
        "simulation_done": False,
        "simulation_reward": 0.0,
        "simulation_history": []
    })


# Invalidar entrenamiento anterior al iniciar uno nuevo
def invalidate_training():
    st.session_state.trained = False
    reset_simulation()


# Marcar entrenamiento solicitado y en curso (deshabilita el boton de entrenamiento)
def begin_training():
    invalidate_training()
    st.session_state.training_started_at = time.perf_counter()
    st.session_state.training_elapsed_seconds = None
    st.session_state.training_requested = True
    st.session_state.training_in_progress = True


# Crear una nueva instancia del agente para la simulacion
def initialize_simulation(random_seed, fully_random=False):
    ss = st.session_state

    if fully_random:
        random_seed = random.SystemRandom().randint(1, 200)

    config = ss.training_config["environment"].copy()
    config["random_state"] = random_seed

    ss.update({
        "simulation_random_state": random_seed,
        "simulation_env": pacman_agent(**config),
        "simulation_step": 0,
        "simulation_done": False,
        "simulation_reward": 0.0,
        "simulation_history": []
    })

# Codificar iconos para renderizado HTML 
@st.cache_data
def encode_icon(path):
    mime = "image/svg+xml" if path.suffix == ".svg" else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f"data:{mime};base64,{encoded}"

# Dibujar entorno del agente (se hace uso de la funcion get_environment() del agente para obtener el grid 
# y get_current_state() para obtener la posicion y orientacion del agente)
def render_environment(env, placeholder):
    grid = env.get_environment()
    state = env.get_current_state()
    orientation = state.get("orientation", state.get("direction"))

    cells = []

    for row in grid:
        for cell in row:
            icon = ICON_MAP["P"].get(orientation) if cell == "P" else ICON_MAP.get(cell)
            image = f'<img src="{encode_icon(icon)}" style="width:40px;height:40px;object-fit:contain;">' if icon else ""

            cells.append(
                '<div style="width:50px;height:50px;'
                'border:1px solid #808080;box-sizing:border-box;'
                'display:flex;align-items:center;justify-content:center;">'
                f'{image}</div>'
            )

    html = (
        f'<div style="display:grid;'
        f'grid-template-columns:repeat({len(grid[0])},50px);'
        'gap:0;width:fit-content;margin:auto;'
        'border:2px solid #808080;">'
        f'{"".join(cells)}</div>'
    )

    placeholder.html(html)
# Ejecutar un paso de simulacion utilizando la Qtable entrenada
def execute_simulation_step(max_steps):
    ss = st.session_state
    env = ss.simulation_env

    if ss.simulation_done:
        return

    possible_actions = env.get_possible_actions()

    if not possible_actions:
        ss.simulation_done = True
        return

    current_state = str(env.get_current_state().values())
    q_values = [ss.q_table.get((current_state, a), 0) for a in possible_actions]

    # Seleccionar accion con mayor valor Q
    best_action = possible_actions[q_values.index(max(q_values))]

    # Ejecutar accion y actualizar indicadores
    reward, next_state, done = env.execute_action(best_action)

    ss.simulation_step += 1
    ss.simulation_reward += reward
    ss.simulation_done = done or ss.simulation_step >= max_steps

    ss.simulation_history.append({
        "step": ss.simulation_step,
        "action": best_action,
        "q_value": max(q_values),
        "reward": reward,
        "status": next_state["status"]
    })

# Mostrar indicadores de simulacion
def render_simulation_status(placeholder):
    ss = st.session_state
    state = ss.simulation_env.get_current_state()
    last = ss.simulation_history[-1] if ss.simulation_history else {}

    status = state["status"]
    if ss.simulation_done and status == "alive":
        status = "timeout"

    with placeholder.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Steps", ss.simulation_step)
        c2.metric("Total reward", f"{ss.simulation_reward:.2f}")
        c3.metric("Last action", last.get("action", "-"))
        c4.metric("Status", status.title())



# Renderizado de pestaña de simulacion
def render_simulation_section():
    st.header("Simulation")
    ss = st.session_state

    # Validar disponibilidad del entrenamiento
    if not ss.trained or ss.training_config is None or ss.q_table is None:
        st.info("Train the agent before starting a simulation.")
        return

    config = ss.training_config["environment"]

    # Parametros heredados del entrenamiento
    st.subheader("Environment configuration")

    params = {
        "Grid dimensions": str(config["grid_dim"]),
        "Obstacles": config["obstacles_number"],
        "State mode": config["state_mode"],
        "Predator mode": "On" if config["predator_mode"] else "Off",
        "Orientation": config["initial_orientation"],
        "Policy": "Greedy"
    }

    for i, (label, value) in enumerate(params.items()):
        if i % 3 == 0:
            cols = st.columns(3)
        cols[i % 3].metric(label, value)

    # Parametros de simulacion
    st.subheader("Simulation controls")

    c1, c2, c3 = st.columns(3)
    fully_random = c1.toggle("Fully random state", value=False, key="simulation_fully_random")
    random_seed = c2.number_input("Random seed", min_value=1, max_value=200,
                                  value=min(max(config["random_state"], 1), 200),
                                  key="simulation_seed", disabled=fully_random)
    delay = c3.number_input("Step delay (seconds)", 0.0, 5.0, FORM_DEFAULTS["simulation"]["step_delay"], 0.1)

    c1, c2, c3 = st.columns(3)
    max_steps = c1.number_input("Maximum steps", min_value=1, value=FORM_DEFAULTS["simulation"]["max_steps"])
    if fully_random:
        c2.metric("Random state used", ss.simulation_random_state if ss.simulation_random_state is not None else "-")
    memory = psutil.virtual_memory()
    with c3:
        style_metrics = """
                        <style>
                        .st-key-simulation_resource_metrics [data-testid="stMetricValue"] {
                            font-size: 0.9375rem !important;
                        }
                        </style>
                        """
        with st.container(key="simulation_resource_metrics"):
            st.markdown(
                style_metrics,
                unsafe_allow_html=True
            )
            st.caption("System usage")
            usage_cols = st.columns(2)
            usage_cols[0].metric(
                "Memory",
                f"{memory.percent:.1f}%",
                f"{memory.used / (1024 ** 3):.1f}/{memory.total / (1024 ** 3):.1f} GB"
            )
            usage_cols[1].metric("CPU", f"{psutil.cpu_percent(interval=0.1):.1f}%")

    # Verificar estado de la simulacion
    if ss.simulation_env is not None:
        status = ss.simulation_env.get_current_state()["status"]
        ss.simulation_done = (
            ss.simulation_done or status != "alive"
            or ss.simulation_step >= max_steps
        )

    # Controles de ejecucion
    c1, c2, c3 = st.columns(3)
    continuous = c1.button("Continuous simulation", disabled=ss.simulation_done,
                           use_container_width=True)
    single_step = c2.button("Step by step", disabled=ss.simulation_done,
                            use_container_width=True)
    reset = c3.button("Reset", use_container_width=True)

    # Reiniciar con una nueva instancia del agente
    if reset:
        initialize_simulation(random_seed, fully_random)
        st.rerun()

    # Crear una nueva instancia al iniciar la simulacion
    if (continuous or single_step) and ss.simulation_env is None:
        initialize_simulation(random_seed, fully_random)

    # Esperar el inicio de la simulacion
    if ss.simulation_env is None:
        st.info("Press Continuous simulation or Step by step to start.")
        return

    # Espacios para tablero e indicadores
    board = st.empty()
    telemetry = st.empty()

    render_environment(ss.simulation_env, board)
    render_simulation_status(telemetry)

    # Ejecutar un solo paso
    if single_step and not ss.simulation_done:
        execute_simulation_step(max_steps)
        st.rerun()

    # Ejecutar simulacion continua
    if continuous and not ss.simulation_done:
        while not ss.simulation_done:
            time.sleep(delay)
            execute_simulation_step(max_steps)
            render_environment(ss.simulation_env, board)
            render_simulation_status(telemetry)

        st.rerun()

    # Mostrar resultado y conservar estado terminal
    if ss.simulation_done:
        status = ss.simulation_env.get_current_state()["status"]

        if status == "success":
            st.success("Simulation completed: goal reached!")
        elif status == "dead":
            st.error(f"Simulation completed: collision on: {ss.simulation_env.collision_position}")
        else:
            st.warning("Simulation stopped: maximum steps reached.")

        st.info("Press Reset to start a new simulation.")


#----------------------------------------------------------------------------------#
# Logica principal de app
#----------------------------------------------------------------------------------#
def main():
    initialize_session_state()

    st.title("Reinforcement Learning Playground MAIA 2026")
    st.caption("Tabular Q-Learning training interface")

    agent_tab, simulation_tab, about_tab = st.tabs(
        ["Agent", "Simulation", "About"]
    )

    with agent_tab:
        _, config = render_training_section()
        training_timer = st.empty()

        if st.session_state.training_requested:
            st.session_state.training_requested = False

            # Actualizar el temporizador de entrenamiento en tiempo real
            def update_training_timer(completed_episodes, total_episodes):
                started_at = st.session_state.training_started_at
                if started_at is not None:
                    elapsed = time.perf_counter() - started_at
                    training_timer.info(
                        f"Training: {completed_episodes}/{total_episodes} episodes — "
                        f"elapsed time {format_elapsed_time(elapsed)}"
                    )

            try:
                train_agent(config, progress_callback=update_training_timer)
            finally:
                started_at = st.session_state.training_started_at
                if started_at is not None:
                    st.session_state.training_elapsed_seconds = time.perf_counter() - started_at
                st.session_state.training_started_at = None
                st.session_state.training_in_progress = False
            st.rerun()

        elapsed_seconds = st.session_state.training_elapsed_seconds
        if elapsed_seconds is not None:
            st.info(f"Elapsed training time: {format_elapsed_time(elapsed_seconds)}")

        if st.session_state.trained:
            st.divider()
            render_training_report()
        else:
            st.info("Train the agent to unlock the training report.")

    with simulation_tab:
        render_simulation_section()

    with about_tab:
        # Pestaña con el autor, la materia, el año y la universidad
        st.markdown("**Author:** Oscar Ferney Gallo, Andres Felipe Becerra")
        st.markdown("**Course:** Aprendizaje por refuerzo")
        st.markdown("**Year:** 2026")
        st.markdown("**University:** Universidad de los Andes")

# Secuencia principal de ejecucion
if __name__ == "__main__":
    main()
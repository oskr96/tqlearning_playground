import numpy as np
from copy import deepcopy

# Declaracion de clase del agente
class pacman_agent():
    #constructor de clase -> por defecto grid 8x8 con 5 obstaculos
    def __init__(self, grid_dim = (8,8), obstacles_number = 5, initial_orientation = 'E', random_state = 42, state_mode = 'full', predator_mode = False):
        # Validar que el numero de obstaculos sea adecuado para el tamaño del tablero
        # Filas y columnas del tablero
        self.rows, self.cols = grid_dim

        # Validar las dimensiones del tablero y que haya espacio suficiente para el pacman, la meta y los obstaculos
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("Grid dimensions must be positive")

        # validar que exista suficiente espacio
        if self.rows * self.cols < 2 + obstacles_number:
            raise ValueError("Not enough space for the pacman, goal, and obstacles")

        # Validar el tipo de predator mode
        if not isinstance(predator_mode, bool):
            raise ValueError("predator_mode must be a boolean")
        
        max_obstacles = self.rows * self.cols - 2

        if not 0 <= obstacles_number <= max_obstacles:
            raise ValueError("Invalid number of obstacles")

        if state_mode not in ('egocentric', 'full'):
            raise ValueError("state_mode must be 'egocentric' or 'full'")
        
        # Semilla de aleatoreidad
        self.rng = np.random.default_rng(random_state) # Semilla para garantizar experimentos diferentes
        # Lista de acciones posibles
        self.actions = ['rotate_left', 'rotate_right', 'move_forward']
        # Lista de orientaciones posibles para el pacman
        self.directions = ['N', 'S', 'E', 'W'] # norte, sur, este, oeste

        # Guardar la orientacion inicial
        self.initial_orientation = initial_orientation

        # variable para almacenar la posicion previa del pacman
        self.prev_position = None

        # Variable para almacenar las posiciones anteriores de los obstaculos
        self.prev_obstacles_position = None

        # Posicion de la casilla de meta
        self.goal_position = (self.rows-1, self.cols-1)
        
        # declarar el estado    
        self.state = {'position': None, 'direction': None, 'obstacles_position': None, 'status':None}
        
        # Declarar el ambiente del pacman e inicializarlo junto con el estado
        self.environment = None

        self.obstacles_number = obstacles_number

        # Parametro para almacenar las coordenadas de colision en caso que ocurra
        self.collision_position = None

        # Reset de ambiente y estado del pacman
        self.state_mode = state_mode
        self.predator_mode = predator_mode
        self.reset_state()

    # Metodo de reset 
    def reset_state(self):
        # Reinicializar el ambiente y el estado del pacman
        self.environment = [[' ']*self.cols for _ in range(self.rows)]
        self.initialize_env_agent()
        # Reiniciar atributos del agente
        self.prev_position = None
        self.prev_obstacles_position = None
        self.action = None
        self.reward = None
        self.collision = False
        self.collision_position = None

    # Metodo para inicializar el ambiente
    def initialize_env_agent(self):
        # Generar posiciones aleatorias para los obstaculos
        # las posiciones (0,0) y la meta estan excluidas, 
        # tambien se excluyen las posiciones ya ocupadas por otros obstaculos
        available_positions = [
            (x, y)
            for x in range(self.rows)
            for y in range(self.cols)
            if (x, y) not in [(0, 0), self.goal_position]
        ]

        # Generar indices aleatorios para los obstaculos
        indices = self.rng.choice(len(available_positions), size=self.obstacles_number, replace=False)
        obstacle_positions = [ available_positions[i] for i in indices]
        # Marcar las posiciones de los obstaculos
        for x, y in obstacle_positions:
                    self.environment[x][y] = '#'

        # Posicion de los obstaculos (cada obstaculo es escencialmente el mismo, 
        # con lo cual se ordenan las posiciones para dismininuir el espacio de estados)
        self.state['obstacles_position'] = tuple(sorted(obstacle_positions))

        self.environment[0][0] = 'P' # Marcar la celda inicial del pacman
        self.environment[self.goal_position[0]][self.goal_position[1]] = 'G' # Marcar la celda de la meta        

        # Posicion de salida del pacman
        self.state['position'] = (0, 0)
        # Dirección por defecto del pacman
        if self.initial_orientation not in self.directions:
            self.state['direction'] = str(self.rng.choice(self.directions)) # Elegir la orientacion al azar
        else:
            self.state['direction'] = str(self.initial_orientation) # Orientacion inicial
        self.state['status'] = 'alive'

    # Metodo que actualiza las posiciones de los obstaculos
    def update_obstacle_positions(self):
        # Asignar nuevas posiciones
        new_obstacle_positions = []
        movements = [(-1, 0), (1, 0), (0, 1), (0, -1)]

        # Mezclar el orden de iteracion para que ningun obstaculo tenga prioridad fija al moverse 
        # en la medida que se esta usando una tupla ordenada
        shuffled_indices = self.rng.permutation(len(self.state['obstacles_position']))

        for idx_obs in shuffled_indices:
            x, y = self.state['obstacles_position'][idx_obs]
            valid_positions = []

            for dx, dy in movements:
                new_x, new_y = x + dx, y + dy

                if (
                    0 <= new_x < self.rows
                    and 0 <= new_y < self.cols
                    # En modo predator, los obstaculos pueden ocupar el lugar del pacman
                    and (self.environment[new_x][new_y] == ' ' 
                         or (self.predator_mode and self.environment[new_x][new_y] == 'P')) 
                    and (new_x, new_y) != self.goal_position
                    and (new_x, new_y) != (0, 0)
                ):
                    valid_positions.append((new_x, new_y))

            if valid_positions:
                idx = self.rng.integers(len(valid_positions))
                new_x, new_y = valid_positions[idx]

                self.environment[x][y] = ' ' # Limpiar la posición anterior del obstaculo

                # Evaluar colision si el obstaculo cae sobre Pacman en predator_mode
                if self.environment[new_x][new_y] == 'P':
                    self.state['status'] = 'dead'
                    self.collision = True
                    self.collision_position = (new_x, new_y)
                    self.environment[new_x][new_y] = 'D'  # Marcar colision con D
                else:
                    self.environment[new_x][new_y] = '#'  # Marcar la nueva posición del obstaculo

                new_obstacle_positions.append((new_x, new_y))

            else:
                # El obstaculo permanece en su posicion en caso de no encontrar ningun movimiento valido
                new_obstacle_positions.append((x, y))

        # Actualizar nuevas posiciones de obstaculos
        # Cada obstaculo es esencialmente el mismo, con lo cual se ordenan las tuplas 
        # para ayudar a reducir el espacio de estados
        self.state['obstacles_position'] = tuple(sorted(new_obstacle_positions))

    # Retornar el ambiente
    def get_environment(self):
        # Puesto que son objetos mutables, se retornan copias para evitar modificaciones
        # accidentales en llamados externos
        return deepcopy(self.environment)

    # En el modo egocentrico, el estado se calcula de la siguiente manera
    def get_egocentric_state(self):
        # En caso de que se encuentre en modo egocentrico, se recalculan las posiciones relativas en una ventana de 3x3
        # de los obstaculos y de la meta con respecto a la posicion actual del pacman
        if(self.state_mode == 'egocentric'):
            x, y = self.state['position']
            gx, gy = self.goal_position
            direction = self.state['direction']

            nearby_obstacles = []
            for ox, oy in self.state['obstacles_position']:
                rel_x, rel_y = ox - x, oy - y
                if abs(rel_x) <= 1 and abs(rel_y) <= 1:
                    nearby_obstacles.append((rel_x, rel_y))

            #calcular la direccion de la meta con respecto a la posicion actual del pacman
            goal_dir = ( int(np.sign(gx - x)), int(np.sign(gy - y)))

            return {
                'position': (0, 0),
                'direction': direction,
                'obstacles_position': tuple(sorted(nearby_obstacles)),
                'goal_direction': goal_dir,
                'status': self.state['status']
            }


    # Retornar el estado actual del agente
    def get_current_state(self):
        #Evaluar si el modo es egocentrico
        if self.state_mode == 'egocentric':
            return deepcopy(self.get_egocentric_state())
        # en caso contrario, se retorna el estado normal
        return deepcopy(self.state)

    # Metodo para obtener las acciones posibles
    def get_possible_actions(self):
        # En caso de que el estado sea terminal no se devuelven acciones
        if(self.is_terminal_state()):
            return []
        
        # Las acciones de girar siempre estaran disponibles
        possible_actions = ['rotate_left', 'rotate_right']
        # La acción de avanzar solo esta disponible si la casilla final esta dentro del tablero, 
        # no se deben tener en cuenta las casillas con obstaculos en la decision porque o si no,
        # no seria aprendizaje por refuerzo
        x, y = self.state['position']
        if self.state['direction'] == 'N' and x > 0:
            possible_actions.append('move_forward')
        elif self.state['direction'] == 'S' and x < self.rows-1:
            possible_actions.append('move_forward')
        elif self.state['direction'] == 'E' and y < self.cols-1:
            possible_actions.append('move_forward')
        elif self.state['direction'] == 'W' and y > 0:
            possible_actions.append('move_forward')

        # Aplicar un shuffle a las acciones posibles para que no haya un sesgo 
        # en el orden de las acciones
        self.rng.shuffle(possible_actions)

        return possible_actions

    # Metodo para ejecutar una acción
    def execute_action(self, action):
        action = str(action)

        # Verificar si la acción es válida antes de ejecutarla
        if action not in self.get_possible_actions():
            raise ValueError(f"Invalid action: {action}")

        # Guardar posiciones anteriores de los obstaculos
        self.prev_obstacles_position = deepcopy(self.state['obstacles_position'])

        # guardar la ultima posicion
        self.prev_position = self.state['position']

        # Tomar la coordenda actual Pacman
        x, y = self.state['position']

        # Ejecutar la acción proporcionada por el agente
        if action == 'rotate_left':
            self.state['direction'] = {'N': 'W', 'W': 'S', 'S': 'E', 'E': 'N'}[self.state['direction']]
        elif action == 'rotate_right':
            self.state['direction'] = {'N': 'E', 'E': 'S', 'S': 'W', 'W': 'N'}[self.state['direction']]
        elif action == 'move_forward':
            if self.state['direction'] == 'N':
                x -= 1
            elif self.state['direction'] == 'S':
                x += 1
            elif self.state['direction'] == 'E':
                y += 1
            elif self.state['direction'] == 'W':
                y -= 1

        # Evaluar si colisiona con un obstaculo
        if self.environment[x][y] == '#':  # Colision con un obstaculo #
            # Retroceder a la posición anterior
            self.state['status'] = 'dead'
            self.environment[self.prev_position[0]][self.prev_position[1]] = ' '  # Limpiar la posición anterior del pacman en caso de colision
            self.environment[x][y] = 'D'  # Marcar la posición de colisión con D
            self.collision_position = (x, y)
            self.collision = True
            self.state['position'] = (x, y)

        # Evaluar si llega a la meta
        elif (x, y) == self.goal_position:
            self.environment[self.prev_position[0]][self.prev_position[1]] = ' '
            self.environment[self.goal_position[0]][self.goal_position[1]] = 'S'  # Marcar la posición de la meta con S de success
            self.state['position'] = self.goal_position
            self.state['status'] = 'success'

        # Validar que no se alcanzo un estado terminal
        if(not self.is_terminal_state()):
            # Limpiar la posición anterior del pacman en el ambiente
            self.environment[self.prev_position[0]][self.prev_position[1]] = ' '

            # Marcar la nueva posición del pacman
            self.environment[x][y] = 'P'

            # Actualizar posicion del Pacman
            self.state['position'] = (x, y)

            # Actualizar posisiciones de los obstaculos en el ambiente
            self.update_obstacle_positions()
            

        # Calcular la recompensa de la acción realizada y almacenar la accion ejecutada
        self.reward = self.get_reward_action(action, self.prev_position)
        self.action = action

        # Retornar la recompensa, el estado, y si es terminal tras la acción realizada
        return self.reward, self.get_current_state(), self.is_terminal_state()

    # Generar recompensas
    # +100 si llega a la meta
    # -20 si colisiona con un obstaculo
    # -1 + 2[d(p_t, g) - d(p_{t+1}, g)] donde p_t es la posicion actual del pacman y g es la posicion de la meta, 
    # y p_{t+1} es la nueva posicion del pacman, se usa para asignar recompensa/penalizacion en funcion de la distancia a la meta
    # distancia a la meta tras el movimiento
    def get_reward_action(self, action, prev_position):
        # Recompensa por llegar a la meta
        if self.state['status'] == 'success':
            return 100
        # Penalización de colision
        if self.collision:
            return -20 # se reduce la penalidad para que se prefiera menos rotar y rotar 
        
        # Otros casos: Distancia de Manhattan
        prev_distance = abs(prev_position[0] - self.goal_position[0]) + abs(prev_position[1] - self.goal_position[1])
        new_distance = abs(self.state['position'][0] - self.goal_position[0]) + abs(self.state['position'][1] - self.goal_position[1])
        return -1 + 2 * (prev_distance - new_distance)

    # Evaluar si esta en un estado terminal
    def is_terminal_state(self):
        return self.state['status'] != 'alive'

    # Evaluar colision
    def get_collision(self):
        return self.collision

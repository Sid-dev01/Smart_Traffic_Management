import os, sys
import subprocess
import time
from typing import Dict, List, Tuple, Any, Optional

import gymnasium as gym
import numpy as np
import traci
from gymnasium import spaces


class TrafficEnv(gym.Env):
    """
    Custom reinforcement learning environment for traffic intersection control using SUMO simulator.
    
    This environment connects to SUMO via TraCI API and provides:
    - Observation space: Queue lengths for each lane + current traffic light phase
    - Action space: Traffic light phases (NS green, EW green)
    - Reward function: Negative of total waiting vehicles (encourages traffic clearing)
    """
    
    def __init__(
        self,
        net_file: str = "intersection.net.xml",
        route_file: str = "intersection.rou.xml",
        gui: bool = False,
        max_steps: int = 1000,
        yellow_time: int = 3,
        green_time: int = 10,
        step_length: float = 1.0,
        sumo_config: Optional[str] = None
    ):
        """
        Initialize the traffic environment.
        
        Args:
            net_file: Path to SUMO network file
            route_file: Path to SUMO route file
            gui: Whether to show SUMO GUI
            max_steps: Maximum steps per episode
            yellow_time: Yellow light duration in steps
            green_time: Minimum green light duration in steps
            step_length: Simulation step length in seconds
            sumo_config: Path to custom SUMO config file
        """
        super().__init__()
        
        self.net_file = net_file
        self.route_file = route_file
        self.gui = gui
        self.max_steps = max_steps
        self.yellow_time = yellow_time
        self.green_time = green_time
        self.step_length = step_length
        self.sumo_config = sumo_config
        
        # Traffic light ID (should match the junction ID in net.xml)
        self.traffic_light_id = "intersection"
        
        # Lane IDs for observation
        self.lane_ids = [
            "north_in_0", "south_in_0", "east_in_0", "west_in_0"
        ]
        
        # Traffic light phases
        # Phase 0: NS green, EW red
        # Phase 1: NS yellow, EW red  
        # Phase 2: NS red, EW green
        # Phase 3: NS red, EW yellow
        self.phases = {
            0: "GGrrrrGGrrrr",  # NS green, EW red
            1: "yyrrrryyrrrr",  # NS yellow, EW red
            2: "rrGGrrrrGGrr",  # NS red, EW green  
            3: "rryyrrrryyrr"   # NS red, EW yellow
        }
        
        # Define observation and action spaces
        self.observation_space = spaces.Box(
            low=0, high=100, shape=(len(self.lane_ids) + 1,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)  # 0: NS green, 1: EW green
        
        # Environment state
        self.current_step = 0
        self.current_phase = 0
        self.phase_timer = 0
        self.sumo_process = None
        self.episode_reward = 0.0
        
    def _start_sumo(self):
        """Start SUMO simulation process."""
        if self.sumo_process is not None:
            self.close()
            
        # Build SUMO command
        sumo_cmd = ["sumo"]
        if self.gui:
            sumo_cmd = ["sumo-gui"]
            
        if self.sumo_config:
            sumo_cmd.extend(["-c", self.sumo_config])
        else:
            sumo_cmd.extend(["-n", self.net_file, "-r", self.route_file])
            
        sumo_cmd.extend([
            "--step-length", str(self.step_length),
            "--no-warnings", "true",
            "--no-step-log", "true"
        ])
        
        # Start SUMO process
        self.sumo_process = subprocess.Popen(
            sumo_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        # Wait for SUMO to start and connect
        time.sleep(2)
        traci.start(sumo_cmd)
        
    def _get_observation(self) -> np.ndarray:
        """Get current observation state."""
        # Get queue lengths for each lane
        queue_lengths = []
        for lane_id in self.lane_ids:
            if lane_id in traci.lane.getIDList():
                # Count vehicles waiting in queue (speed < 0.1 m/s)
                waiting_vehicles = traci.lane.getLastStepHaltingNumber(lane_id)
                queue_lengths.append(waiting_vehicles)
            else:
                queue_lengths.append(0)
        
        # Add current phase as one-hot encoding
        phase_encoding = [1.0 if self.current_phase == 0 else 0.0]  # 1 for NS green, 0 for EW green
        
        observation = np.array(queue_lengths + phase_encoding, dtype=np.float32)
        return observation
        
    def _get_reward(self) -> float:
        """Calculate reward based on current state."""
        # Negative reward for total waiting vehicles (encourages clearing traffic)
        total_waiting = 0
        for lane_id in self.lane_ids:
            if lane_id in traci.lane.getIDList():
                total_waiting += traci.lane.getLastStepHaltingNumber(lane_id)
        
        # Additional penalty for long queues
        max_queue_penalty = 0
        for lane_id in self.lane_ids:
            if lane_id in traci.lane.getIDList():
                queue_length = traci.lane.getLastStepHaltingNumber(lane_id)
                if queue_length > 5:  # Penalty for queues longer than 5 vehicles
                    max_queue_penalty += (queue_length - 5) * 0.5
                    
        reward = -total_waiting - max_queue_penalty
        return float(reward)
        
    def _change_phase(self, action: int):
        """Change traffic light phase based on action."""
        if action == 0:  # NS green
            target_phase = 0
        else:  # EW green
            target_phase = 2
            
        if self.current_phase != target_phase:
            # First set yellow phase
            if self.current_phase == 0:  # Currently NS green
                traci.trafficlight.setPhase(self.traffic_light_id, 1)  # NS yellow
            else:  # Currently EW green
                traci.trafficlight.setPhase(self.traffic_light_id, 3)  # EW yellow
                
            self.current_phase = target_phase
            self.phase_timer = 0
            
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take (0: NS green, 1: EW green)
            
        Returns:
            observation: New observation state
            reward: Reward for this step
            terminated: Whether episode is terminated
            truncated: Whether episode is truncated
            info: Additional information
        """
        # Change traffic light phase if needed
        self._change_phase(action)
        
        # Run simulation for one step
        traci.simulationStep()
        self.current_step += 1
        self.phase_timer += 1
        
        # Get observation and reward
        observation = self._get_observation()
        reward = self._get_reward()
        self.episode_reward += reward
        
        # Check if episode is done
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        # Additional termination condition: no vehicles in simulation
        if traci.simulation.getMinExpectedNumber() == 0:
            terminated = True
            
        info = {
            "current_step": self.current_step,
            "current_phase": self.current_phase,
            "episode_reward": self.episode_reward,
            "total_waiting": sum(traci.lane.getLastStepHaltingNumber(lane_id) 
                               for lane_id in self.lane_ids 
                               if lane_id in traci.lane.getIDList())
        }
        
        return observation, reward, terminated, truncated, info
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed
            options: Reset options
            
        Returns:
            observation: Initial observation
            info: Reset information
        """
        try:
            traci.close()
        except Exception as e:
            pass

        traci.start(self.sumo_cmd)

        if seed is not None:
            np.random.seed(seed)
            
        # # Close existing simulation
        if traci.is_connected():
            traci.close()
            
        # Start new simulation
        self._start_sumo()
        
        # Reset environment state
        self.current_step = 0
        self.current_phase = 0
        self.phase_timer = 0
        self.episode_reward = 0.0
        
        # Set initial traffic light phase
        traci.trafficlight.setPhase(self.traffic_light_id, 0)
        
        # Get initial observation
        observation = self._get_observation()
        
        info = {
            "current_step": self.current_step,
            "current_phase": self.current_phase,
            "episode_reward": self.episode_reward
        }
        
        return observation, info

    import os, sys

    if 'SUMO_HOME' in os.environ:
        tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
        sys.path.append(tools)
    else:
        sys.exit("Please set the SUMO_HOME environment variable!")

    import traci
    print(traci.__file__)
        
    def close(self):
        """Close the environment and clean up resources."""
        try:
            # Just try to close the connection, and handle the exception if it's already closed.
            traci.close()
        except Exception as e:
            # This will catch the error if the connection is not active
            print(f"TraCI connection was already closed. Error: {e}")
            pass

        # if 'traci' in sys.modules:
        # # The correct method is traci.is_connected()
        #     if traci.is_connected():
        #         traci.close()
        #         print("TraCI connection closed.")
        #     else:
        #         print("TraCI was not connected.")
            
        if self.sumo_process is not None:
            self.sumo_process.terminate()
            self.sumo_process.wait()
            self.sumo_process = None
            print("Sumo Process terminated.")
            
    def render(self, mode: str = "human"):
        """Render the environment (SUMO GUI handles this)."""
        if mode == "human" and not self.gui:
            print(f"Step: {self.current_step}, Phase: {self.current_phase}, Reward: {self.episode_reward:.2f}")
            
    def get_phase_info(self) -> Dict[str, Any]:
        """Get current traffic light phase information."""
        return {
            "current_phase": self.current_phase,
            "phase_timer": self.phase_timer,
            "phase_string": self.phases.get(self.current_phase, "unknown")
        }


def test_environment():
    """Test the traffic environment with random actions."""
    env = TrafficEnv(gui=True, max_steps=100)
    
    try:
        obs, info = env.reset()
        print(f"Initial observation: {obs}")
        print(f"Initial info: {info}")
        
        for step in range(50):
            action = env.action_space.sample()  # Random action
            obs, reward, terminated, truncated, info = env.step(action)
            
            print(f"Step {step}: Action={action}, Reward={reward:.2f}, "
                  f"Terminated={terminated}, Truncated={truncated}")
            
            if terminated or truncated:
                break
                
    finally:
        env.close()


if __name__ == "__main__":
    test_environment()

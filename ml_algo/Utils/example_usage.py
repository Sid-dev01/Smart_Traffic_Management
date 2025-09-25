"""
Example usage of the TrafficEnv reinforcement learning environment.

This script demonstrates how to:
1. Create and configure the traffic environment
2. Run episodes with random actions
3. Train a simple RL agent (optional)
"""

import numpy as np
import matplotlib.pyplot as plt
from traffic_env import TrafficEnv


def run_random_episode(env, max_steps=100, render=True):
    """Run a single episode with random actions."""
    obs, info = env.reset()
    episode_reward = 0
    step_rewards = []
    
    print(f"Starting episode with {max_steps} steps")
    print(f"Initial observation: {obs}")
    
    for step in range(max_steps):
        # Random action
        action = env.action_space.sample()
        
        # Take step
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        step_rewards.append(reward)
        
        if render:
            print(f"Step {step}: Action={action}, Reward={reward:.2f}, "
                  f"Total Reward={episode_reward:.2f}")
            print(f"  Queue lengths: {obs[:-1]}")
            print(f"  Current phase: {'NS Green' if obs[-1] > 0.5 else 'EW Green'}")
        
        if terminated or truncated:
            print(f"Episode ended at step {step}")
            break
    
    return episode_reward, step_rewards


def run_multiple_episodes(num_episodes=5):
    """Run multiple episodes and collect statistics."""
    env = TrafficEnv(gui=False, max_steps=200)
    
    episode_rewards = []
    all_step_rewards = []
    
    try:
        for episode in range(num_episodes):
            print(f"\n=== Episode {episode + 1}/{num_episodes} ===")
            reward, step_rewards = run_random_episode(env, max_steps=200, render=False)
            episode_rewards.append(reward)
            all_step_rewards.extend(step_rewards)
            
            print(f"Episode {episode + 1} total reward: {reward:.2f}")
    
    finally:
        env.close()
    
    # Print statistics
    print(f"\n=== Statistics over {num_episodes} episodes ===")
    print(f"Average episode reward: {np.mean(episode_rewards):.2f}")
    print(f"Std episode reward: {np.std(episode_rewards):.2f}")
    print(f"Min episode reward: {np.min(episode_rewards):.2f}")
    print(f"Max episode reward: {np.max(episode_rewards):.2f}")
    
    return episode_rewards, all_step_rewards


def plot_results(episode_rewards, step_rewards):
    """Plot training results."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Episode rewards
    ax1.plot(episode_rewards, 'b-', linewidth=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Episode Rewards')
    ax1.grid(True)
    
    # Step rewards (smoothed)
    window_size = min(50, len(step_rewards) // 10)
    if window_size > 1:
        smoothed_rewards = np.convolve(step_rewards, np.ones(window_size)/window_size, mode='valid')
        ax2.plot(smoothed_rewards, 'r-', linewidth=2, label=f'Smoothed (window={window_size})')
    else:
        ax2.plot(step_rewards, 'r-', linewidth=1, label='Raw')
    
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Step Reward')
    ax2.set_title('Step Rewards (Smoothed)')
    ax2.grid(True)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('traffic_env_results.png', dpi=150, bbox_inches='tight')
    plt.show()


def simple_q_learning_example():
    """Simple Q-learning example (very basic)."""
    env = TrafficEnv(gui=False, max_steps=100)
    
    # Simple Q-table: state discretized, 2 actions
    q_table = np.zeros((10, 10, 10, 10, 2, 2))  # 4 queue lengths + phase, 2 actions
    learning_rate = 0.1
    discount_factor = 0.9
    epsilon = 0.1
    
    try:
        for episode in range(100):
            obs, _ = env.reset()
            episode_reward = 0
            
            for step in range(50):
                # Discretize state
                state = (
                    min(int(obs[0]), 9),  # north queue
                    min(int(obs[1]), 9),  # south queue  
                    min(int(obs[2]), 9),  # east queue
                    min(int(obs[3]), 9),  # west queue
                    int(obs[4])  # phase
                )
                
                # Epsilon-greedy action selection
                if np.random.random() < epsilon:
                    action = env.action_space.sample()
                else:
                    action = np.argmax(q_table[state])
                
                # Take action
                next_obs, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                
                # Q-learning update
                next_state = (
                    min(int(next_obs[0]), 9),
                    min(int(next_obs[1]), 9),
                    min(int(next_obs[2]), 9),
                    min(int(next_obs[3]), 9),
                    int(next_obs[4])
                )
                
                best_next_action = np.argmax(q_table[next_state])
                td_target = reward + discount_factor * q_table[next_state][best_next_action]
                q_table[state][action] += learning_rate * (td_target - q_table[state][action])
                
                if terminated or truncated:
                    break
            
            if episode % 20 == 0:
                print(f"Episode {episode}, Reward: {episode_reward:.2f}")
    
    finally:
        env.close()
    
    print("Q-learning training completed!")


if __name__ == "__main__":
    print("Traffic Environment Example Usage")
    print("=" * 40)
    
    # Test single episode
    print("\n1. Running single episode with random actions...")
    env = TrafficEnv(gui=False, max_steps=100)
    try:
        reward, step_rewards = run_random_episode(env, max_steps=50, render=True)
        print(f"Episode completed with total reward: {reward:.2f}")
    finally:
        env.close()
    
    # Test multiple episodes
    print("\n2. Running multiple episodes...")
    episode_rewards, all_step_rewards = run_multiple_episodes(num_episodes=3)
    
    # Plot results
    print("\n3. Plotting results...")
    plot_results(episode_rewards, all_step_rewards)
    
    # Simple Q-learning example
    print("\n4. Running simple Q-learning example...")
    simple_q_learning_example()
    
    print("\nExample completed!")

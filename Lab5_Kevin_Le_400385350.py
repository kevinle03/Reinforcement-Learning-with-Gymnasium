import gymnasium as gym
from state_discretizer import StateDiscretizer

import numpy as np
import matplotlib.pyplot as plt
import pickle
from collections import deque
import os

class LunarLanderAgent:
    def __init__(self, model_type='qlearn', base_alpha=0.1, gamma=0.99, eps=1.0, eps_decay=0.99, eps_min = 0.01, eps_save = 0.01, eps_expsarsa = None, num_tilings=32, tiles_per_dim=8, iht_size=4096, save_dir='agent_models'):
        """
        Initialize your agent here.

        This method is called when you create a new instance of your agent.
        Use this method to initialize variables, load models from files, etc.
        """

        # Initialize environment
        self.env = gym.make('LunarLander-v3')

        # Initialize state discretizer
        self.state_discretizer = StateDiscretizer(self.env, num_tilings=num_tilings, tiles_per_dim=tiles_per_dim, iht_size=iht_size)

        # initialize Q-table
        self.q_table = np.zeros((4, self.state_discretizer.iht_size))
        # initialize best Q-table
        self.best_q_table = np.zeros((4, self.state_discretizer.iht_size))

        # determine which method to use
        self.sarsa = True if model_type=='sarsa' else False
        self.qlearn = True if model_type=='qlearn' else False
        self.esarsa = True if model_type=='expsarsa' else False

        # we are on-policy if we use Sarsa, and for expected Sarsa we can decide
        self.on_policy = True if self.sarsa or (self.esarsa and eps_expsarsa is None) else False # if no eps_expsarsa value for Expected Sarsa target policy is passed, then its on-policy
        self.eps_expsarsa = eps_expsarsa # if we use Expected Sarsa and we are off-policy, we can decide what epsilon we want for our target policy (if equal 0, then Expected Sarsa is the same as Q-learning)

        # Initialize any other parameters and variables
        self.alpha = base_alpha / self.state_discretizer.num_tilings # learning rate
        self.gamma = gamma # discount factor
        self.eps = eps # exploration rate for our behaviour policy
        self.eps_decay = eps_decay # rate at which exploration rate decays
        self.eps_min = eps_min # minimum value for epsilon
        self.eps_save = eps_save # begin saving model after epsilon has decayed at least to this value

        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def select_action(self, state_features, eps):
        """
        Given a state, select an action to take.

        Args:
            state_features (array): The current discretized state of the environment.
            eps: Epsilon value for the epsilon-greedy policy

        Returns:
            int: The action to take.
            float: Q-value of taking that action given the current state
        """

        # determine whether to select explore action or exploit action
        explore = np.random.binomial(n=1, p=eps) # returns 1 with probability=eps and 0 with probability=1-eps

        # select action
        if explore:
            selected_action = np.random.randint(0, 4) # select action randomly
            action_Q_value = np.sum(self.q_table[selected_action, state_features]) # find Q_value of selected action (expression given from lab instructions)
        else:
            # find the action that gives the highest Q_value, given the current state
            all_Q_values = np.sum(self.q_table[:, state_features], axis=1) # sum q_table values at indices in state_features for all 4 possible actions
            selected_action = np.argmax(all_Q_values) # find the action with highest Q_value
            action_Q_value = all_Q_values[selected_action]

        return selected_action, action_Q_value
        
    def train(self, num_episodes):
        """
        Train your agent.

        Args:
            num_episodes (int): Number of episodes to train for.
        """

        # initialize behaviour policy's epsilon value
        eps = self.eps

        # if we are using Expected Sarsa, we also have control over its target policy's epsilon value
        if self.on_policy and self.esarsa:
            eps_expsarsa = eps
        elif self.esarsa:
            eps_expsarsa = self.eps_expsarsa

        recent_rewards = deque(maxlen=100) # store the last 100 episodes rewards
        all_rewards = [] # store rewards of all episodes
        MA_rewards = [] # store the last 100 rewards moving average (first 99 episodes will average over less samples than 100)
        best_q_table = None # best q_table achieved from training
        best_model_episode = None # episode of the best model

        first_save = True # initially save the model once epsilon is sufficiently low

        for episode in range(num_episodes):
            state, _ = self.env.reset() # Reset environment to start a new episode
            # Discretize the state
            state_features = self.state_discretizer.discretize(state)

            # sarsa requires action selection once, and subsequent action selections are done inside the update() function
            if self.sarsa:
                action, Q_value = self.select_action(state_features, eps) # choose first action based on the observed state and epsilon greedy policy derived from Q
            # run the episode
            episode_over = False
            total_reward = 0

            while not episode_over:
                if not self.sarsa:
                    # q-learning and expected sarsa needs to choose action every iteration because action selected in update() function is off-policy (even if expected sarsa is on-policy, it doesn't sample for an action, it only finds the expectation)
                    action, Q_value = self.select_action(state_features, eps) # choose action based on the observed state and epsilon greedy policy derived from Q
                
                # from gymnasium documentation
                next_state, reward, terminated, truncated, _ = self.env.step(action) # take the selected action and observe next_state and reward
                total_reward += reward # add reward to total reward
                episode_over = terminated or truncated # update loop termination condition

                # Discretize next state
                next_state_features = self.state_discretizer.discretize(next_state)

                # update Q-table/weights
                if self.sarsa:
                    next_action = self.update(state_features, action, reward, next_state_features, eps, episode_over) # sarsa is on-policy so we pass in eps
                    # for sarsa, next_action selected to update Q-table/weights in the update() function is used as action for the next iteration
                    action = next_action
                elif self.qlearn:
                    _ = self.update(state_features, action, reward, next_state_features, 0, episode_over) # q-learning is off-policy and we learn the optimal policy so we pass in eps=0
                else:
                    _ = self.update(state_features, action, reward, next_state_features, eps_expsarsa, episode_over)
                
                state_features = next_state_features # next state becomes current state
   
                   
            # append this episode's cumulative reward to list of cumulative rewards
            recent_rewards.append(total_reward)
            all_rewards.append(total_reward)
            MA_reward = np.mean(recent_rewards)
            MA_rewards.append(MA_reward)

            # decay epsilon
            eps = max(eps * self.eps_decay, self.eps_min)

            # decay Expected Sarsa's target policy epsilon if applicable
            if self.on_policy and self.esarsa:
                eps_expsarsa = eps

            # need to check current model with best model and if better then save model (check the last 100 moving average)
            if eps <= self.eps_save:
                if first_save:
                    best_q_table = self.q_table
                    best_model_MA_reward = MA_reward
                    best_model_episode = episode
                    first_save = False
                elif MA_reward > best_model_MA_reward:
                    best_q_table = self.q_table
                    best_model_MA_reward = MA_reward
                    best_model_episode = episode

        # create file name for model
        current_model = 'qlearn' if self.qlearn else ('sarsa' if self.sarsa else 'expsarsa')
        file_name = f"{current_model}-alpha={agent.alpha}-gamma={agent.gamma}-eps={agent.eps}-eps_decay={agent.eps_decay}"
        if agent.eps_expsarsa is not None:
            file_name += f"-eps_expsarsa={agent.eps_expsarsa}"
        file_path = f"{self.save_dir}/" + file_name + ".pkl"
        # update the current q_table to the best_q_table (because current q_table will be from after the last episode, not q_table after the best episode)
        self.q_table = best_q_table
        self.save_model(file_path)

        return all_rewards, MA_rewards, best_model_episode


    def update(self, state_features, action, reward, next_state_features, eps, done, Q_value=None):
        """
        Update your agent's knowledge based on the transition.

        Args:
            state_features (array): The previous discretized state.
            action (int): The action taken.
            Q_value (float): calculated Q_value given previous state and action taken
            reward (float): The reward received.
            next_state_features (array): The new discretized state after the action.
            eps (float): epsilon value to determine to action selection policy
            done (bool): Whether the episode has ended.
        """

        # if episode has ended, we don't want to make any updates
        if done:
            return None

        if self.esarsa: # if model is Expected Sarsa, we need to find the expected Q-value
            next_Q_value = 0 # expected Q-value
            next_action, greedy_Q_value = self.select_action(next_state_features, 0) # eps parameter equal 0 means no exploration (greedy)
            # note, next_action is the greedy action
            next_Q_value += greedy_Q_value * (1-eps+eps/4) # probability of greedy action is probability of exploitation plus probability of exploration divided by 4, because in exploration there is a 1/4 probability of the greedy action
            if eps > 0:
                explore_actions = [i for i in range(4) if i != next_action] # remaining actions excluding the greedy action
                # find the Q_value of the 3 possible actions and sum
                Q_value_sum = np.sum(self.q_table[np.ix_(explore_actions, next_state_features)]) # sum q_table values over indices in next_state_features and over all 3 possible actions
                # note: np.ix_() allows for using both explore_actions and next_state_features lists as 2D indexes
                next_Q_value += Q_value_sum * eps/4       
        else: # if model is Sarsa or Q-learning, simply find Q_value and next_action based on their respective policies (for Q-learning, eps=0 because it needs max(Q(St+1, a)) which is Q-value based on optimal policy, instead of Q(St+1,At+1) for Sarsa where At+1 is selected based on current policy)
            next_action, next_Q_value = self.select_action(next_state_features, eps)         

        # update q-table
        if not Q_value: # check if Q_value is None
            Q_value = np.sum(self.q_table[action, state_features]) # find Q_value for previous state and action
        self.q_table[action, state_features] += self.alpha * (reward + self.gamma * next_Q_value - Q_value) # q_table elements at all 32 indices in state_features gets updated

        return next_action # note: sarsa will use this next_action value as next iteration's action, but q-learning and expected sarsa will not

    def test(self, num_episodes, seed=None):
        """
        Test the agent by using the trained model and interacting greedily with the environment
        
        Args:
            num_episodes (int): Number of episodes to test for.
        """
        # we use greedy policy for testing
        eps = 0

        recent_rewards = deque(maxlen=100) # store the last 100 episodes rewards
        all_rewards = [] # store rewards of all episodes
        MA_rewards = [] # store the last 100 rewards moving average (first 99 episodes will average over less samples than 100)

        for _ in range(num_episodes):
            state, _ = self.env.reset(seed=seed) # Reset environment to start a new episode
            # Discretize the state
            state_features = self.state_discretizer.discretize(state)

            # run the episode
            episode_over = False
            total_reward = 0

            while not episode_over:
                # choose action
                action, _ = self.select_action(state_features, eps) # choose action based on the observed state and epsilon greedy policy derived from Q
                
                # from gymnasium documentation
                next_state, reward, terminated, truncated, _ = self.env.step(action) # take the selected action and observe next_state and reward
                total_reward += reward # add reward to total reward
                episode_over = terminated or truncated # update loop termination condition

                # Discretize next state
                next_state_features = self.state_discretizer.discretize(next_state)

                state_features = next_state_features # next state becomes current state
   
                   
            # append this episode's cumulative reward to list of cumulative rewards
            recent_rewards.append(total_reward)
            all_rewards.append(total_reward)
            MA_reward = np.mean(recent_rewards)
            MA_rewards.append(MA_reward)

        return all_rewards, MA_rewards

    def save_model(self, file_name):
        """
        Save your agent's model to a file.

        Args:
            file_name (str): The file name to save the model.
        """

        data_dictionary = self.__dict__.copy() # create a dictionary of all class variables
        del data_dictionary['env'] # exclude self.env
        with open(file_name, 'wb') as f:
            pickle.dump(data_dictionary, f) # pickle the dictionary

    def load_model(self, file_name):
        """
        Load your agent's model from a file.

        Args:
            file_name (str): The file name to load the model from.
        """
        
        with open(file_name, 'rb') as f:
            loaded_data = pickle.load(f)
        
        self.__dict__.update(loaded_data)
        
    def plot_training_results(self, all_rewards, ma_rewards, file_path):
        """
        Plots the training results showing both raw episode rewards and the moving average.
        
        Args:
            all_rewards (list): List of rewards for every episode.
            ma_rewards (list): List of moving average rewards.
        """
        plt.figure(dpi=300)
        
        # Plot all rewards with low opacity (alpha) to show variance/noise
        plt.plot(all_rewards, label='Episode Reward', color='dodgerblue', alpha=0.3)
        
        # Plot the moving average with high opacity and a distinct color to show the trend
        ma_xaxis = range(100, len(ma_rewards))
        plt.plot(ma_xaxis, ma_rewards[100:], label='100-Episode Moving Average', color='darkorange', linewidth=2)
        
        plt.title('LunarLander Reward Over Many Episodes')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save the plot
        plt.savefig(file_path) 

if __name__ == '__main__':

    model = 'sarsa' # 'qlearn' or 'sarsa' or 'expsarsa'

    agent = LunarLanderAgent(model_type=model, base_alpha=0.5, gamma=0.99, eps=1, eps_decay=0.99, eps_min=0.01, eps_save=0.01, eps_expsarsa=None, num_tilings=32, tiles_per_dim=8, iht_size=4096, save_dir='agent_models_test')

    train = True # set to true if want to train with above hyperparameters
    test = None # add model path if want to test

    if train:
        current_model = 'qlearn' if agent.qlearn else ('sarsa' if agent.sarsa else 'expsarsa')
        file_name = f"{current_model}-alpha={agent.alpha}-gamma={agent.gamma}-eps={agent.eps}-eps_decay={agent.eps_decay}"
        if agent.eps_expsarsa is not None:
            file_name += f"-eps_expsarsa={agent.eps_expsarsa}" 

        print(f"Training agent with configuration: " + file_name)

        num_training_episodes = 2000  # Define the number of training episodes
        train_all_rewards, train_MA_rewards, best_model_episode = agent.train(num_training_episodes)

        file_path = f"{agent.save_dir}/" + file_name + "-train.png"
        agent.plot_training_results(train_all_rewards, train_MA_rewards, file_path)

        print(f"Best 100-episode moving average reward is {train_MA_rewards[best_model_episode]}")
        print(f"Best model was at episode {best_model_episode}")

        # Test the trained model
        num_testing_episodes = 1000
        test_all_rewards, test_MA_rewards = agent.test(num_testing_episodes)

        file_path = f"{agent.save_dir}/" + file_name + "-test.png"
        agent.plot_training_results(test_all_rewards, test_MA_rewards, file_path)

        print(f"Average reward over the last 100 test episodes is {test_MA_rewards[-1]}")

    if test is not None:
        agent.load_model(test)

        current_model = 'qlearn' if agent.qlearn else ('sarsa' if agent.sarsa else 'expsarsa')
        file_name = f"{current_model}-alpha={agent.alpha}-gamma={agent.gamma}-eps={agent.eps}-eps_decay={agent.eps_decay}"
        if agent.eps_expsarsa is not None:
            file_name += f"-eps_expsarsa={agent.eps_expsarsa}"
        
        # Test the loaded model
        num_testing_episodes = 1000
        test_all_rewards, test_MA_rewards = agent.test(num_testing_episodes)

        file_path = f"{agent.save_dir}/" + file_name + "-test.png"
        agent.plot_training_results(test_all_rewards, test_MA_rewards, file_path)

        print(f"Average reward over the last 100 test episodes is {test_MA_rewards[-1]}")

    # test best agent from Q-learning, Sarsa and Expected Sarsa
    best_qlearn_model_file = 'agent_models/qlearn-alpha=0.003125-gamma=0.99-eps=1-eps_decay=0.99.pkl'
    best_sarsa_model_file = 'agent_models/sarsa-alpha=0.015625-gamma=0.99-eps=1-eps_decay=0.99.pkl'
    best_expsarsa_model_file = 'agent_models/expsarsa-alpha=0.003125-gamma=0.99-eps=1-eps_decay=0.99.pkl'

    # initialize and load the models
    qlearn_agent = LunarLanderAgent()
    qlearn_agent.load_model(best_qlearn_model_file)
    sarsa_agent = LunarLanderAgent()
    sarsa_agent.load_model(best_sarsa_model_file)
    expsarsa_agent = LunarLanderAgent()
    expsarsa_agent.load_model(best_expsarsa_model_file)
    
    seed = 5350

    qlearn_agent.env = gym.make('LunarLander-v3', render_mode='human')
    reward, _ = qlearn_agent.test(1, seed=seed)
    print(f"Best Q-Learning model got a reward of {reward}")
    
    sarsa_agent.env = gym.make('LunarLander-v3', render_mode='human')
    reward, _ = sarsa_agent.test(1, seed=seed)
    print(f"Best Sarsa model got a reward of {reward}")

    expsarsa_agent.env = gym.make('LunarLander-v3', render_mode='human')
    reward, _ = expsarsa_agent.test(1, seed=seed)
    print(f"Best Expected Sarsa model got a reward of {reward}")

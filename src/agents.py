import random
import tensorflow as tf
import numpy as np
from mesa import Agent, Model
from mesa.time import BaseScheduler

class FarmAgent(Agent):
    def __init__(self, unique_id, model, lstm_model, base_moisture=60.0):
        super().__init__(unique_id, model)
        self.soil_moisture = base_moisture + random.uniform(-5, 5)
        self.irrigating = False
        self.lstm_model = lstm_model

    def step(self):
        # Predict next moisture (simulate LSTM or use real one if loaded)
        try:
            input_data = np.random.rand(1, 10, 14)
            prediction = self.lstm_model.predict(input_data, verbose=0)
            predicted = float(prediction[0][0])
        except Exception:
            predicted = self.soil_moisture - random.uniform(0, 3)

        # Decision logic
        self.irrigating = predicted < 58 and self.model.water_reserve > 0
        if self.irrigating:
            self.model.water_reserve -= 10
            self.soil_moisture += 5
        else:
            self.soil_moisture -= random.uniform(0.5, 2)

        self.soil_moisture = max(0, min(100, self.soil_moisture))

class FarmModel(Model):
    def __init__(self, n_agents=5, water_reserve=100):
        self.schedule = BaseScheduler(self)
        self.water_reserve = water_reserve
        self.lstm_model = self._load_model()
        for i in range(n_agents):
            agent = FarmAgent(i, self, self.lstm_model)
            self.schedule.add(agent)

    def _load_model(self):
        try:
            model = tf.keras.models.load_model("/content/AgriEdge/models/agriedge_lstm.h5", compile=False)
            return model
        except Exception:
            print("⚠️ LSTM model not found, using random predictor.")
            return None

    def step(self):
        irrigations = 0
        for agent in self.schedule.agents:
            agent.step()
            if agent.irrigating:
                irrigations += 1
        print(f"💧 Water left: {self.water_reserve:.1f} | Irrigations: {irrigations}")

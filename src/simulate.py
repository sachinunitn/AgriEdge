import matplotlib.pyplot as plt
from src.agents import FarmModel

def run_simulation(days=20, agents=5, water_reserve=100):
    model = FarmModel(n_agents=agents, water_reserve=water_reserve)
    moisture_records = {i: [] for i in range(agents)}

    for day in range(1, days + 1):
        print(f"\n🌦️ Day {day}")
        model.step()
        for agent in model.schedule.agents:
            moisture_records[agent.unique_id].append(agent.soil_moisture)
            print(f"  Agent {agent.unique_id} | Moisture: {agent.soil_moisture:.2f}% | Irrigating: {agent.irrigating}")

    # plot results
    for i, vals in moisture_records.items():
        plt.plot(vals, label=f"Agent {i}")
    plt.xlabel("Day")
    plt.ylabel("Soil Moisture (%)")
    plt.title("Soil Moisture per Agent Over Time")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    run_simulation()

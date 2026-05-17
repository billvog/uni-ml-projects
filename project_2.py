"""
Υπολογιστική Νοημοσύνη και Μηχανική Μάθηση: Project 2

Όνομα: Βασίλης Βογιατζής

Βιβλιοθήκες: numpy, scikit-fuzzy (skfuzzy), random
"""

import numpy as np
import random
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# Fuzzy logic airplane speed controller


def setup_fuzzy_controller():
    # Define input/output variables
    speed = ctrl.Antecedent(np.arange(0, 601, 1), "speed")
    altitude = ctrl.Antecedent(np.arange(0, 40001, 1), "altitude")
    speed_adjustment = ctrl.Consequent(np.arange(-50, 51, 1), "speed_adjustment")

    # Define membership functions for speed (knots)
    speed["very_slow"] = fuzz.trimf(speed.universe, [0, 100, 200])
    speed["slow"] = fuzz.trimf(speed.universe, [150, 225, 300])
    speed["medium"] = fuzz.trimf(speed.universe, [250, 350, 450])
    speed["fast"] = fuzz.trimf(speed.universe, [350, 450, 550])
    speed["very_fast"] = fuzz.trimf(speed.universe, [450, 525, 600])

    # Define membership functions for altitude (feet)
    altitude["very_low"] = fuzz.trimf(altitude.universe, [0, 5000, 10000])
    altitude["low"] = fuzz.trimf(altitude.universe, [5000, 12500, 20000])
    altitude["medium"] = fuzz.trimf(altitude.universe, [15000, 25000, 35000])
    altitude["high"] = fuzz.trimf(altitude.universe, [25000, 32500, 40000])
    altitude["very_high"] = fuzz.trimf(altitude.universe, [30000, 35000, 40000])

    # Define membership functions for speed adjustment (%)
    speed_adjustment["large_decrease"] = fuzz.trimf(
        speed_adjustment.universe, [-50, -35, -20]
    )
    speed_adjustment["small_decrease"] = fuzz.trimf(
        speed_adjustment.universe, [-30, -15, 0]
    )
    speed_adjustment["maintain"] = fuzz.trimf(speed_adjustment.universe, [-10, 0, 10])
    speed_adjustment["small_increase"] = fuzz.trimf(
        speed_adjustment.universe, [0, 15, 30]
    )
    speed_adjustment["large_increase"] = fuzz.trimf(
        speed_adjustment.universe, [20, 35, 50]
    )

    # Define fuzzy rules (aviation safety logic)
    # Very slow speed rules
    rule1 = ctrl.Rule(
        speed["very_slow"] & altitude["very_low"], speed_adjustment["large_increase"]
    )
    rule2 = ctrl.Rule(
        speed["very_slow"] & altitude["low"], speed_adjustment["large_increase"]
    )
    rule3 = ctrl.Rule(
        speed["very_slow"] & altitude["medium"], speed_adjustment["small_increase"]
    )
    rule4 = ctrl.Rule(
        speed["very_slow"] & altitude["high"], speed_adjustment["small_increase"]
    )
    rule5 = ctrl.Rule(
        speed["very_slow"] & altitude["very_high"], speed_adjustment["small_increase"]
    )

    # Slow speed rules
    rule6 = ctrl.Rule(
        speed["slow"] & altitude["very_low"], speed_adjustment["small_increase"]
    )
    rule7 = ctrl.Rule(
        speed["slow"] & altitude["low"], speed_adjustment["small_increase"]
    )
    rule8 = ctrl.Rule(speed["slow"] & altitude["medium"], speed_adjustment["maintain"])
    rule9 = ctrl.Rule(speed["slow"] & altitude["high"], speed_adjustment["maintain"])

    # Medium speed rules
    rule10 = ctrl.Rule(
        speed["medium"] & altitude["very_low"], speed_adjustment["small_increase"]
    )
    rule11 = ctrl.Rule(speed["medium"] & altitude["low"], speed_adjustment["maintain"])
    rule12 = ctrl.Rule(
        speed["medium"] & altitude["medium"], speed_adjustment["maintain"]
    )
    rule13 = ctrl.Rule(speed["medium"] & altitude["high"], speed_adjustment["maintain"])
    rule14 = ctrl.Rule(
        speed["medium"] & altitude["very_high"], speed_adjustment["maintain"]
    )

    # Fast speed rules
    rule15 = ctrl.Rule(
        speed["fast"] & altitude["very_low"], speed_adjustment["small_decrease"]
    )
    rule16 = ctrl.Rule(
        speed["fast"] & altitude["low"], speed_adjustment["small_decrease"]
    )
    rule17 = ctrl.Rule(speed["fast"] & altitude["medium"], speed_adjustment["maintain"])
    rule18 = ctrl.Rule(
        speed["fast"] & altitude["high"], speed_adjustment["small_decrease"]
    )

    # Very fast speed rules
    rule19 = ctrl.Rule(
        speed["very_fast"] & (altitude["low"] | altitude["very_low"]),
        speed_adjustment["large_decrease"],
    )
    rule20 = ctrl.Rule(
        speed["very_fast"]
        & (altitude["medium"] | altitude["high"] | altitude["very_high"]),
        speed_adjustment["small_decrease"],
    )

    # Create control system
    all_rules = [
        rule1,
        rule2,
        rule3,
        rule4,
        rule5,
        rule6,
        rule7,
        rule8,
        rule9,
        rule10,
        rule11,
        rule12,
        rule13,
        rule14,
        rule15,
        rule16,
        rule17,
        rule18,
        rule19,
        rule20,
    ]

    speed_control = ctrl.ControlSystem(all_rules)
    speed_controller = ctrl.ControlSystemSimulation(speed_control)

    return speed_controller


def generate_flight_data(n_samples=500):
    np.random.seed(42)
    data = []
    phases = ["takeoff", "climb", "cruise", "descent", "landing"]

    for _ in range(n_samples):
        phase = np.random.choice(phases)

        if phase == "takeoff":
            speed = np.random.normal(180, 20)
            altitude = np.random.uniform(0, 8000)
        elif phase == "climb":
            speed = np.random.normal(280, 25)
            altitude = np.random.uniform(8000, 25000)
        elif phase == "cruise":
            speed = np.random.normal(420, 20)
            altitude = np.random.normal(32000, 3000)
        elif phase == "descent":
            speed = np.random.normal(300, 30)
            altitude = np.random.uniform(10000, 30000)
        else:  # landing
            speed = np.random.normal(170, 15)
            altitude = np.random.uniform(0, 5000)

        # Clamp to valid ranges
        speed = np.clip(speed, 0, 600)
        altitude = np.clip(altitude, 0, 40000)

        data.append(
            {"speed": round(speed, 1), "altitude": round(altitude, 0), "phase": phase}
        )

    return data


def demo_fuzzy_controller():
    print("=" * 70)
    print("=== Fuzzy logic airplane speed controller ===")
    print("=" * 70)
    print("\nDataset: 500 synthetic flight scenarios (generated in code)\n")

    # Setup controller
    print("Initializing fuzzy logic controller...")
    controller = setup_fuzzy_controller()

    # Generate dataset
    print("Generating synthetic flight data...\n")
    dataset = generate_flight_data(500)

    # Process scenarios
    print("Processing flight scenarios...\n")
    print("Sample Results (showing first 10):")
    print("-" * 70)

    results = []
    for i, scenario in enumerate(dataset):
        try:
            # Set inputs
            controller.input["speed"] = scenario["speed"]
            controller.input["altitude"] = scenario["altitude"]

            # Compute output
            controller.compute()
            adjustment = controller.output["speed_adjustment"]
            results.append(adjustment)

            # Display first 10 scenarios
            if i < 10:
                print(f"\nScenario {i + 1} [{scenario['phase']}]:")
                print(
                    f"  Input: Speed = {scenario['speed']} knots, Altitude = {scenario['altitude']:.0f} ft"
                )
                print(f"  Output: Speed Adjustment = {adjustment:+.1f}%")
        except KeyError:
            # If computation fails, use 0 as default (maintain speed)
            adjustment = 0.0
            results.append(adjustment)
            if i < 10:
                print(f"\nScenario {i + 1} [{scenario['phase']}]:")
                print(
                    f"  Input: Speed = {scenario['speed']} knots, Altitude = {scenario['altitude']:.0f} ft"
                )
                print(f"  Output: Speed Adjustment = {adjustment:+.1f}% (default)")

    # Summary statistics
    print(f"\n{'=' * 70}")
    print("\nSummary Statistics (500 scenarios):")
    print(f"  Average speed adjustment: {np.mean(results):+.1f}%")
    print(f"  Min adjustment: {np.min(results):+.1f}%")
    print(f"  Max adjustment: {np.max(results):+.1f}%")
    print(f"  Std deviation: {np.std(results):.1f}%")

    # Categorize results
    large_increase = sum(1 for r in results if r > 20)
    small_increase = sum(1 for r in results if 5 < r <= 20)
    maintain = sum(1 for r in results if -5 <= r <= 5)
    small_decrease = sum(1 for r in results if -20 <= r < -5)
    large_decrease = sum(1 for r in results if r < -20)

    print("\n  Breakdown by recommendation:")
    print(
        f"    - Large increase (>20%): {large_increase} scenarios ({100 * large_increase / len(results):.1f}%)"
    )
    print(
        f"    - Small increase (5-20%): {small_increase} scenarios ({100 * small_increase / len(results):.1f}%)"
    )
    print(
        f"    - Maintain (-5% to +5%): {maintain} scenarios ({100 * maintain / len(results):.1f}%)"
    )
    print(
        f"    - Small decrease (-20% to -5%): {small_decrease} scenarios ({100 * small_decrease / len(results):.1f}%)"
    )
    print(
        f"    - Large decrease (<-20%): {large_decrease} scenarios ({100 * large_decrease / len(results):.1f}%)"
    )

    print(f"\n{'=' * 70}\n")


# Particle swarm optimization (PSO) knapsack solver

# PSO Parameters
SWARM_SIZE = 30
MAX_ITERATIONS = 100
W = 0.7  # Inertia weight
C1 = 1.4  # Cognitive coefficient
C2 = 1.4  # Social coefficient
V_MAX = 6.0  # Velocity clamping


class Item:
    def __init__(self, weight, value, name=""):
        self.weight = weight
        self.value = value
        self.name = name


class Particle:
    def __init__(self, n_items):
        # Binary position (0 or 1 for each item)
        self.position = np.random.randint(0, 2, n_items)
        # Continuous velocity
        self.velocity = np.random.uniform(-V_MAX, V_MAX, n_items)
        # Personal best
        self.pbest_position = self.position.copy()
        self.pbest_fitness = -np.inf
        self.fitness = -np.inf


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -500, 500)))


def calculate_fitness(position, items, capacity):
    total_weight = 0
    total_value = 0

    for i, included in enumerate(position):
        if included == 1:
            total_weight += items[i].weight
            total_value += items[i].value

    # Hard constraint: return 0 if over capacity
    if total_weight > capacity:
        return 0

    return total_value


def repair_solution(position, items, capacity):
    total_weight = sum(items[i].weight for i in range(len(items)) if position[i] == 1)

    # Already feasible
    if total_weight <= capacity:
        return position

    # Get included items with their value/weight ratios
    included_items = [
        (i, items[i].value / items[i].weight)
        for i in range(len(items))
        if position[i] == 1
    ]
    # Sort by ratio (ascending) to remove worst items first
    included_items.sort(key=lambda x: x[1])

    # Remove items until feasible
    new_position = position.copy()
    for item_idx, _ in included_items:
        new_position[item_idx] = 0
        total_weight -= items[item_idx].weight
        if total_weight <= capacity:
            break

    return new_position


def update_velocity(particle, gbest_position):
    n_items = len(particle.position)
    r1 = np.random.random(n_items)
    r2 = np.random.random(n_items)

    cognitive = C1 * r1 * (particle.pbest_position - particle.position)
    social = C2 * r2 * (gbest_position - particle.position)

    particle.velocity = W * particle.velocity + cognitive + social
    particle.velocity = np.clip(particle.velocity, -V_MAX, V_MAX)


def update_position(particle):
    probs = sigmoid(particle.velocity)
    particle.position = np.array([1 if random.random() < p else 0 for p in probs])


def pso_knapsack(items, capacity, verbose=True):
    random.seed(42)
    np.random.seed(42)

    n_items = len(items)

    # Initialize swarm
    particles = [Particle(n_items) for _ in range(SWARM_SIZE)]
    gbest_position = None
    gbest_fitness = -np.inf

    # Initialize particles
    for particle in particles:
        # Repair initial position
        particle.position = repair_solution(particle.position, items, capacity)

        # Evaluate fitness
        particle.fitness = calculate_fitness(particle.position, items, capacity)
        particle.pbest_fitness = particle.fitness
        particle.pbest_position = particle.position.copy()

        # Update global best
        if particle.fitness > gbest_fitness:
            gbest_fitness = particle.fitness
            gbest_position = particle.position.copy()

    # Main PSO loop
    for iteration in range(MAX_ITERATIONS):
        for particle in particles:
            # Update velocity and position
            update_velocity(particle, gbest_position)
            update_position(particle)

            # Repair if needed
            particle.position = repair_solution(particle.position, items, capacity)

            # Evaluate fitness
            particle.fitness = calculate_fitness(particle.position, items, capacity)

            # Update personal best
            if particle.fitness > particle.pbest_fitness:
                particle.pbest_fitness = particle.fitness
                particle.pbest_position = particle.position.copy()

            # Update global best
            if particle.fitness > gbest_fitness:
                gbest_fitness = particle.fitness
                gbest_position = particle.position.copy()

        # Progress update
        if verbose and (iteration + 1) % 10 == 0:
            print(f"Iteration {iteration + 1}: Best Value = {gbest_fitness}")

    return gbest_position, gbest_fitness


def get_knapsack_input():
    print("=" * 70)
    print("=== KNAPSACK PROBLEM - PSO SOLVER ===")
    print("=" * 70)
    print("\nDataset: User-provided items and capacity")
    print("Algorithm: Binary Particle Swarm Optimization (from scratch)\n")

    # Get capacity
    while True:
        try:
            capacity = float(input("Enter knapsack capacity: "))
            if capacity <= 0:
                print("Capacity must be positive.")
                continue
            break
        except ValueError:
            print("Invalid input. Enter a number.")

    # Get number of items
    while True:
        try:
            n_items = int(input("Enter number of items: "))
            if n_items <= 0:
                print("Number of items must be positive.")
                continue
            break
        except ValueError:
            print("Invalid input. Enter an integer.")

    # Get item details
    items = []
    print(f"\nEnter details for {n_items} items:")
    for i in range(n_items):
        print(f"\nItem {i + 1}:")

        while True:
            try:
                weight = float(input("  Weight: "))
                if weight <= 0:
                    print("  Weight must be positive.")
                    continue
                break
            except ValueError:
                print("  Invalid input. Enter a number.")

        while True:
            try:
                value = float(input("  Value: "))
                if value <= 0:
                    print("  Value must be positive.")
                    continue
                break
            except ValueError:
                print("  Invalid input. Enter a number.")

        name = input("  Name (optional, press Enter to skip): ").strip()
        if not name:
            name = f"Item_{i + 1}"

        items.append(Item(weight, value, name))

    return items, capacity


def demo_pso_knapsack():
    items, capacity = get_knapsack_input()

    print("\n" + "-" * 70)
    print(f"Running PSO ({SWARM_SIZE} particles, {MAX_ITERATIONS} iterations)...\n")

    # Solve using PSO
    best_position, best_fitness = pso_knapsack(items, capacity, verbose=True)

    # Extract solution
    selected_indices = [i for i in range(len(items)) if best_position[i] == 1]
    total_weight = sum(items[i].weight for i in selected_indices)
    total_value = best_fitness

    # Display solution
    print("\n" + "-" * 70)
    print("=== SOLUTION ===\n")

    if selected_indices:
        print("Selected Items:")
        for idx, item_idx in enumerate(selected_indices, 1):
            item = items[item_idx]
            print(
                f"  {idx}. {item.name:<15} - Weight: {item.weight}, Value: {item.value}"
            )

        print(f"\nTotal Value: {total_value}")
        print(f"Total Weight: {total_weight} / {capacity}")
        print(f"Capacity Used: {100 * total_weight / capacity:.1f}%")
        if total_weight > 0:
            print(f"Efficiency: {total_value / total_weight:.2f} (value per weight)")
    else:
        print("No items selected (no feasible solution found)")

    print("\n" + "=" * 70 + "\n")


# Main menu


def main():
    while True:
        print("\n" + "=" * 70)
        print(" MENU")
        print("=" * 70)
        print("\nSelect program to run:")
        print("  1. Fuzzy logic airplane speed controller")
        print("  2. PSO knapsack solver")
        print("  0. Exit")

        choice = input("\nEnter choice: ").strip()

        if choice == "1":
            print()
            demo_fuzzy_controller()
        elif choice == "2":
            print()
            demo_pso_knapsack()
        elif choice == "0":
            print("\nExiting...")
            break
        else:
            print("\nInvalid choice. please try again.")


if __name__ == "__main__":
    main()

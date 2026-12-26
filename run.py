"""
Unified Application Launcher & Mode Selector.
Modes:
  Mode 1: Autonomous Robotic Arm Manipulation (OpenMANIPULATOR-X + MuJoCo + Qwen2.5-VL)
  Mode 2: Project SIGHT — AI Smart Glasses Simulation (Indoor Assistive Navigation)
"""

import sys
import os
import argparse

# Add workspace directory to Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))


def print_mode_banner():
    print("\n" + "=" * 70)
    print("      AUTONOMOUS AI ROBOTICS & ASSISTIVE INTELLIGENCE PLATFORM     ")
    print("=" * 70)
    print(" [1] ROBOTIC ARM MANIPULATION (OpenMANIPULATOR-X + MuJoCo)")
    print("     - Tabletop pick-and-place, stacking, multi-camera, AR HUD")
    print("\n [2] PROJECT SIGHT: AI SMART GLASSES (Assistive Navigation)")
    print("     - Indoor rooms, obstacle avoidance, hazard alerts, OCR, Find-My-Object")
    print("\n [3] RUN COMPREHENSIVE VERIFICATION SUITES (Tests 1-12 & SIGHT 1-11)")
    print("=" * 70)


def launch_menu():
    print_mode_banner()
    try:
        choice = input("\nSelect Simulation Mode [1, 2, or 3] (default 1): ").strip()
    except (EOFError, KeyboardInterrupt):
        choice = "1"

    if choice == "2":
        from assistive_navigation.interface.assistive_dashboard import launch_assistive_dashboard
        launch_assistive_dashboard()
        return 0
    elif choice == "3":
        print("\n--- Running Mode 1: Robotic Arm Verification ---")
        from vlm_robotics.tests.test_suite import run_all_tests
        res1 = run_all_tests()
        print("\n--- Running Mode 2: Project SIGHT Verification ---")
        from assistive_navigation.tests.test_assistive_suite import run_all_assistive_tests
        res2 = run_all_assistive_tests()
        return 0 if (res1 == 0 and res2 == 0) else 1
    else:
        # Default Mode 1: Robotic Arm
        from vlm_robotics.main import main as arm_main
        sys.argv = [sys.argv[0], "--gui"]
        return arm_main()


def main():
    # Detect if any arm-specific flags are passed without --mode
    has_arm_flags = any(arg in sys.argv for arg in ["--gui", "-g", "--command", "-c", "--viewer", "-v"])
    has_sight_flags = any(arg in sys.argv for arg in ["--sight", "--glasses", "--sight-gui"])

    if has_sight_flags:
        from assistive_navigation.interface.assistive_dashboard import launch_assistive_dashboard
        launch_assistive_dashboard()
        return 0

    if has_arm_flags:
        from vlm_robotics.main import main as arm_main
        return arm_main()

    parser = argparse.ArgumentParser(
        description="Unified Launcher: Robotic Arm & AI Smart Glasses Simulation"
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["arm", "sight", "glasses"],
        default=None,
        help="Select active simulation mode: 'arm' (Robotic Arm) or 'sight' (AI Smart Glasses)"
    )
    parser.add_argument("--sight", action="store_true", help="Launch Project SIGHT Smart Glasses Dashboard")
    parser.add_argument("--glasses", action="store_true", help="Launch Project SIGHT Smart Glasses Dashboard")
    parser.add_argument("--test", "-t", action="store_true", help="Run automated verification test suites")
    parser.add_argument("--test-sight", action="store_true", help="Run Project SIGHT smart glasses test suite only")
    parser.add_argument("--test-arm", action="store_true", help="Run robotic arm test suite only")
    parser.add_argument("--menu", action="store_true", help="Display interactive terminal mode menu")

    # Pass-through arguments for robotic arm
    parser.add_argument("--gui", "-g", action="store_true", help="Launch Robotic Arm GUI")
    parser.add_argument("--command", "-c", type=str, default=None, help="Execute natural language command on arm")
    parser.add_argument("--viewer", "-v", action="store_true", help="Launch MuJoCo interactive 3D viewer")

    args, unknown = parser.parse_known_args()

    if args.test_sight:
        from assistive_navigation.tests.test_assistive_suite import run_all_assistive_tests
        return run_all_assistive_tests()

    if args.test_arm:
        from vlm_robotics.tests.test_suite import run_all_tests
        return run_all_tests()

    if args.test:
        from vlm_robotics.tests.test_suite import run_all_tests
        r1 = run_all_tests()
        from assistive_navigation.tests.test_assistive_suite import run_all_assistive_tests
        r2 = run_all_assistive_tests()
        return 0 if (r1 == 0 and r2 == 0) else 1

    if args.mode in ("sight", "glasses") or args.sight or args.glasses:
        from assistive_navigation.interface.assistive_dashboard import launch_assistive_dashboard
        launch_assistive_dashboard()
        return 0

    if args.mode == "arm" or args.gui or args.command or args.viewer:
        from vlm_robotics.main import main as arm_main
        return arm_main()

    # If no flags or --menu, launch interactive selector
    return launch_menu()


if __name__ == "__main__":
    sys.exit(main())

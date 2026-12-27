from mtctc.config import MTCTCConfig
from mtctc.env import MTCTCEnv

def main():
    env = MTCTCEnv(MTCTCConfig(seed=7))

    try:
        env.reset(seed=7)
        state = env.oracle_state()

        print("ORACLE STATE TYPE:", type(state))

        if isinstance(state, dict):
            print("\nKEYS:", list(state.keys()))

            for key, value in state.items():
                print(f"\n{key}:")
                print("Type:", type(value))

                if hasattr(value, "shape"):
                    print("Shape:", value.shape)
                    print("Sample:", value[:2])
                elif isinstance(value, (list, tuple)):
                    print("Length:", len(value))
                    print("Sample:", value[:2])
                else:
                    print("Value:", value)

        else:
            print(state)

    finally:
        env.close()


if __name__ == "__main__":
    main()

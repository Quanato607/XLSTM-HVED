"""Legacy train entry point using the shared split and checkpoint protocol."""
from train import main


if __name__ == "__main__":
    main(model_name="U_HVEDDuSFEmViLDFNet3D", num_epochs=3000)

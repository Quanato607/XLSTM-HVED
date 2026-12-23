"""Legacy Pretrain entry point using the shared split and checkpoint protocol."""
from Pretrain import main


if __name__ == "__main__":
    main(model_name="U_HVEDConvNet3D", num_epochs=300)

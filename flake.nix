{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { self, nixpkgs, ... }:
  let
    system = "x86_64-linux";
    pkgs = import nixpkgs {
      inherit system;
      config = {
        allowUnfree = true;
        cudaSupport = true;
      };
    };
  in {
    devShells.${system}.default = pkgs.mkShell {
      packages = with pkgs.python311Packages; [
        numpy
        pandas
        matplotlib
        torch
        torchvision
        detectron2
        jupyter
        (opencv4.override {
          enableGtk2 = true;
        })
      ];

      shellHook = ''
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
      '';
    };
  };
}

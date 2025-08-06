## Usage

paper : https://github.com/tomgoldstein/loss-landscape?tab=readme-ov-file

train pinn models and visualize the loss landscape 
```sh
python hpinn_main_label.py \
    --system convection \
    --beta=1 \
    --seed=0 \
    --collocation_seed 0 \
    --hc none \
    --save_model xxx
```
output 
model_file : model_0.t7

```sh
mpirun -n 4 
python visualize_ll.py 
    --beta=1 \
    --model_file=model_0.t7 \
    --model_file2=model_1.t7 \   # optional
    --model_file3=model_2.t7 \   # optional
    --cal_way = model / eigenvectors \
    --x=-1:1:51 --y=-1:1:51 \
    --dir_type weights --xnorm filter --xignore biasbn --ynorm filter --yignore biasbn  --plot
```
output 
surf_file : xxxxx.h5
2d plot  * 4

```sh
python h52vtp.py --surf_file path_to_surf_file --surf_name train_loss --zmax  10 --log
```
output
a vtk file

Open the .vtp file with ParaView. In ParaView, open the .vtp file with the VTK reader. Click the eye icon in the Pipeline Browser to make the figure show up. You can drag the surface around, and change the colors in the Properties window.

If the surface appears extremely skinny and needle-like, you may need to adjust the "transforming" parameters in the left control panel. Enter numbers larger than 1 in the "scale" fields to widen the plot.

Select Save screenshot in the File menu to save the image.


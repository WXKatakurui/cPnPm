This is the two-dimensional DHIT case for cPnPm setting. To get the results shown in the paper, following:

1. The resolution of the mesh is set by the parameters 'n_ele' in x- and y-directions in file 'numerical_setup.json', 'poly_order' is set to 1 here (cP2Px);

2. The reconstructed order is set by setting the paremeter 'r' in ..\jaxtnf\spatial_solvers\reconstructors\projection_ls_2d
	and  setting the paremeter 'self.poly_order_x_ho' and 'self.poly_order_y_ho'  in ..\jaxtnf\spatial_solvers\dgsem in the class 'Mesh2D' equal to m.  
	For example, to reproduce the results of cP2P6, set r=4 (m = n + r), and self.poly_order_x_ho = 6, self.poly_order_y_ho = 6;

3. The figure of vortex at the fianl time will shown automatically;

4. The total computation time will print on the screen;

5. To save the files of the simulation results, using the code below "## for save the simulation results" in Main_NS.py;

6. The errors are provided in ./errors. The figure can be get by running "error_evolution_Q_16x16_p2px.py"

Finally, all the setting on the time step and results in the paper are given in the file "simulation_info.xlsx"

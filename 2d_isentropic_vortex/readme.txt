This is the two-dimensional isentropic vortex case for cPnPm setting. To get the convergence order shown in the paper, following:

1. The resolution of the mesh is set by the parameters 'n_ele' in x- and y-directions in file 'numerical_setup.json', 'poly_order' is set to 1 here (cP1Px);

2. The reconstructed order is set by setting the paremeter 'r' in ..\jaxtnf\spatial_solvers\reconstructors\projection_ls_2d
	and  setting the paremeter 'self.poly_order_x_ho' and 'self.poly_order_y_ho'  in ..\jaxtnf\spatial_solvers\dgsem in the class 'Mesh2D' equal to m.  
	For example, to reproduce the results of cP1P3, set r=2 (m = n + r), and self.poly_order_x_ho = 3, self.poly_order_y_ho = 3;

3. To change the Riemann solver, change the keywords of "riemann_solver" as "roe" or "laxfriedrichs";

4. The L1, L2, Linf error and the Flops per step will print on the screen.

Finally, all the setting on the time step and results in the paper are given in the file "convergence_order.xlsx"

# Fully Connected Neural Network for Cell Growth Prediction #
The objective of this project was to design a fully connected neural network to predict the specific growth rate, death rate and production rate based on seven cell culture variables: temperature, pH, glucose, glutamine, lactate, ammonia and viable cell density. 
Modeling and predicting cellular kinetics is difficult due to the interactions between nutrients, byproducts and cell culture conditions. By optimizing network hyperparameters, this project provides a fast alternative to experimental procedures for bioprocess monitoring and optimization.
## Highlights ##
-	Predicts the specific growth rate, specific production rate and specific death rate simultaneously from seven cell culture parameters using a Fully Connected Neural Network.
-	Executes a grid search across 960 combinations of hidden layer architectures, activation functions, learning rates, batch sizes and weight decay values to identify the optimal model configurations.
-	Validates the optimal model using 4-fold cross-validations, visualized in multi-panel training/validation loss curves.
-	 Evaluates individual hyperparameter impact through 3-fold cross-validation by vary one parameter at a time and plotting the error trends.
-	 Compares the neural network’s test performance against a polynomial regression model (degrees 1 to 5) using RMSE and NRMSE for all kinetic rate targets.
## Environment ##
-	Python (v3.14.7)
-	pandas (v3.0.6)
-	matplotlib (v3.11.0)
-	numpy (2.5.2)
-	scikit-learn (1.9.0)
-	pytorch
## Code Design ##
### Data Loading ###
Dataset was loaded using Pandas library, which reads CSV named “dataset_cell_growth_7factor.csv” which contains all cell growth data into a DataFrame. The first three columns are designated for target variables while the other are considered input features. These columns are converted into NumPy arrays to allow them to process by the code. Afterwards datasets are divided into training and testing groups using ‘train_test_split’, with 4 out of the 5 datasets being allocated for training, while the rest are used to test the accuracy of the model. 

### FullyConnectedNeuralNetwork Class ###
The main user-defined class used in the workflow is the ‘FullyConnectedNeuralNetwork’ class. The class handles model fitting and predicting based on the FNN architecture definition. 
#### __init__ ####
The constructor method handles the creation of class variables. Mainly, its important to note here that each instance of the class needs to have the following parameters specified by the user: 
-	Hidden layers layout
-	Activation function
-	Learning rate
-	Number of epochs
-	Batch size
-	Weight decay
#### build_model ####
This method is used to define the model architecture dynamically using the user-specified activation function and hidden-layer configuration.
First, the number of nodes in the input layer is defined as the number of input features. Next, a for-loop iterates over each user-specified hidden layer. During each iteration, the “nn” module from PyTorch is used to create a fully connected layer linking the previous layer to the current one. The layer is then appended to the ‘seq_stack’ list, which stores the network architecture. The selected activation function is also appended after each hidden layer.
Once all hidden layers have been added, the final output layer is appended to the stack. The complete network is then initialized using nn.Sequential, which connects the layers in the order they were created. Finally, the mean squared error (MSE) loss function and the AdamW optimizer are initialized using the user-defined training hyperparameters.
#### train_iteration ####
This method is used to complete training for a single epoch. The method iterates over the mini-batches created during data loading using a for-loop. For each batch, predictions of target variables are made using the batch’s feature values. Next, the batch’s loss is calculated. The gradient is then computed from the loss via backpropagation, and the network weights are updated using this information and the optimizer. Finally, once all batches are processed, the method cumulates the loss for that epoch. 
#### predict ####
This method is used to generate predictions using unseen data. Network is switched to evaluation mode, and gradient computations are disabled to save on computational resources. Forward propagation using the defined model is used here to perform the predictions by running the input data through the network. To do this, data is first scaled to perform the calculations, then returned to their original units at the end of the method’s code.
#### valid_iteration #####
This method is used to evaluate model performance using the validation data set. The gradient calculations are also disabled when using the model with this function. The method mainly computes validation predictions are their corresponding MSE loss. The reported loss is then later used to assess model performance and select ideal model hyperparameters.
#### fit ####
“fit” is the main training routine within the class. First, the method splits the data into the appropriate training and validation sets using ‘train_test_split’. The data from both sets is then scaled and converted into PyTorch tensors so that it can be used with the PyTorch library functions used later for model fitting. The data is then fed into a ‘DataLoader’ to split it into batches of user-specified size. The model is then built using ‘build_model’ according to the user specifications. Of note, two arrays are also defined, ‘loss_train_history’ and ‘loss_valid_history’, for tracking the loss over the epochs for plotting later.
Next, a for-loop is used to iterate over each epoch. Training is performed and the training loss is computed using train_iteration. The loss on the validation set is also computed using ‘valid_iteration’. The losses are then stored in the ‘loss_train_history’ and ‘loss_valid_history arrays’. With the losses computed, they can then be compared to those from the previous epochs. If the validation loss is reduced, the model is saved as the best model in ‘best_model_state’ using deepcopy.
Finally, the model is rebuilt using the best state that was determined during the training loop. This ensures the model that is saved is the best that was seen, and not simply the one with the weights determined during the last epoch.
### Hyperparameter Optimization Grid Search ###
There is a grid search algorithm within the program that will check different combinations of neural network hyperparameters. First, a ‘param_grid’ variable is defined, which stores possible values for five hyperparameters: ‘hidden_layers’, ‘activation’, ‘learning_rate’, ‘batch_size’, and ‘weight_decay’. ‘ParameterGrid’ creates all the possible combinations of these hyperparameters so that the program can explore various neural network designs and training approaches.
For every combination of parameters, there is a for-loop that initializes a new ‘FullyConnectedNeuralNetwork’ based on current parameters and trains it for 50 epochs. Afterward, the neural network uses the testing dataset to generate predictions and calculate RMSE and NRMSE. Moreover, 1000 bootstrap iterations are performed to estimate the standard deviation of RMSE.
All the performance metrics are stored in a Pandas ‘DataFrame’ that is saved as “table_grid_search.csv” and allows comparing different settings. This grid search algorithm works depending on ‘doHPOpt’ variable, which controls this section of the program.
### Model Evaluation and Validation ###
*The code/workflow described in this section is contained within the “if doCV:” block of main.py

Once the ideal hyperparameters have been determined, the optimized model's performance is evaluated using 4-fold cross validation.
First, ‘KFold’ is used to generate the four data folds that will be used. ‘records_cv’ and histories arrays are also instantiated to store performance metrics and loss histories, respectively, for later visualization.
Next, a for-loop is used to iterate over each fold. For each fold, the model is retrained using the optimized hyperparameters and fold-specific training data. Then, fold-specific test data is used to generate target predictions and calculate performance metrics (RMSE and NRMSE) for that fold. These are then stored in ‘records_cv’. The loss history for that fold is also stored in the histories array.
The records_cv data are then exported into .csv tables using Pandas DataFrames. Both the raw performance metrics for each target in each fold, as well as the mean and standard deviation of each performance metric across all folds for each target, are exported as table_4fold_cv_results.csv and table_4fold_cv_summary.csv, respectively.
histories is used to plot loss curves using Matplotlib. A 2x2 grid is generated, showing the training and validation loss curves for each of the folds. These show the convergence behavior of the optimal neural network over the epochs used for training.
### Hyperparameter Analysis ###
*The code/workflow described in this section is contained within the “if doSensitivity:” block of main.py
  
An additional workflow was used to evaluate the effect of individual hyperparameters on model performance. This was done similarly to the optimized model evaluation, however this time 3-fold cross validation was used.
First, a sensitivity grid is defined. This dictionary contains a series of values for each hyperparameter to be compared. For each hyerparameter, 2 values larger/more complex and 2 values smaller/less complex than the optimized value are included.
Next, KFold is used again to define the splitting of data. A records_cv2 array is also defined to store performance information, identically to how records_cv was used previously. A double nested for-loop is then used to iterate over each value to be tested in the sensitivity grid. In each loop iteration, the grid to be used for training is established as the grid of best parameterized found during optimizations, with one of the values replaced with the value in the sensitivity grid corresponding to that iteration. The model is then retrained 3 times using those hyperparameters, once for each fold and its corresponding data set. Performance metric calculations are performed, and results are appended to records_cv2, similarly to the optimized neural network’s performance analysis. 
The information in records_cv2 is then used to generate raw and summarized results tables, as well as plots visualizing the impact on mean NRMSE for each individual change of the hyperparameters.
### Model Comparison ###
Neural networks are complex and resource intensive programs to run, especially when compared to simpler models such as polynomial regression. For this reason, this section creates a polynomial model to evaluate whether the increased resource requirements of a neural network are warranted by a higher accuracy. This model provides a simple baseline that can be used to compare the neural network
This section starts by creating a pipeline that will standardize the input values, transforms the inputs into polynomial combinations, and then create a linear regression model. After creating the pipeline, a parameter grid is defined containing all polynomial degrees that will be considered for the model (degree 1-5). After creating the pipeline and parameter grid, a  four-fold cross validation search is performed, using both RMSE and R^2 as scoring parameters. Each degree is evaluated using 4 training and validation splits. The model is then refit using the best average RMSE across the four folds and the best polynomial degree and corresponding RMSE are printed to the console. A table of all tested degrees is exported to the table “poly_grid_search_CV_results.csv”, comparing the RMSE, RMSE standard deviation, R^2, and R^2 standard deviation.
After determining the best polynomial degree, it uses this model to predict the original datasets’ target values. Then, the interquartile range (IQR) is calculated for each target variable as a normalization factor for each RMSE. A for-loop is used to find the RMSE for each target which is then divided by the IQR to calculate the NRMSE. The target, its RMSE and its NRMSE are then appended to a list and a pandas data frame is used to generate a table with the three targets, RMSE and NRMSE. The results are then exported to the table “table_polynomial_test_performance.csv”
## Analysis ##
### Hyperparameter Optimization ###
To identify the optimal hyperparameters for the neural network while keeping computational costs low, a grid search was performed across 960 unique hyperparameter combinations using a standard train-test split. Each model was trained for 100 epochs.
#### Level Distribution and Design ####
Rather than distributing the levels equally to each hyperparameter, the levels were allocated based on each parameter’s sensitivity and functional behaviour.
- Epochs:   50 epochs was selected to balance training convergence against the runtime of evaluating 960 grid configurations. Preliminary test runs indicated that 50 epochs provided sufficient time for loss to plateau across the learning rates used while minimizing unnecessary computation. 
-	Number of Neurons (3 Levels): We initially chose to look at three level of neurons 4, 8, and 16. A rule thumb with starting an initial number of neurons is 1) the number of neurons should between the size of the input and output layer and 2) should be 2/3 the size of the input, then plus the output. Using these we came up with the we chose to do 4 and 8 neurons to fit these descriptions. 16 was added to see if increase number of neurons are need would increase performance in general, after the start point.
-	Hidden Layers (3 levels): 1, 2, and 3 hidden layers were chosen for the search space. Generally, for smaller datasets, 1 or 2 hidden layers are often sufficient. A single hidden layer can capture simpler nonlinear relationships, while two hidden layers allow the network to learn more complex relationships, although this increases training time and model complexity. Three hidden layers were also included to investigate whether additional network depth could improve the model's ability to capture complex relationships. However, since the dataset is relatively limited, deeper architectures may increase the risk of overfitting. Including all three options allows the effect of network depth on predictive performance to be compared.
-	Activation Functions (4 levels): Four commonly used activation functions (relu, leaky relu, tanh, and sigmoid) were selected to compare their performance and determine which was best suited for modelling the nonlinear relationships in the dataset.
-	Learning Rate (3 levels): Three values spaced on a logarithmic scale (1e-2, 1e-3, 1e-4) were tested to capture the slow, moderate and large weight update regimes. The learning rate controls step size along the gradient during optimization and strongly influences both convergence speed and final accuracy (Yu & Zhu, 2020), while also regularizing through its interactions with batch size and weight decay (Smith, 2018). If the learning rate is too small, error decreases too slowly to achieve convergence (Yu & Zhu, 2020) and can promote overfitting (Smith, 2018); if the rate is too large, weight updates overshoot the loss minima and cause oscillations or divergence (Yu & Zhu, 2020). 
-	Batch Size (4 levels): Four powers of two (32, 128, 512, 2048) were selected as batch sizes. The smaller batches improve generalization by introducing noise to escape local minima whereas larger batch sizes provide lower variance estimates.
-	Weight Decay (4 levels): Weight decay shrinks network weight towards zero at each update step to prevent unconstrained weights from memorizing noise and also to keep weight norms small to prevent prediction oscillations due to input data perturbations (Krogh & Hertz, 1991; Zhang et al., 2018). That being said, excessive weight decay brings weights too close to zero and cause underfitting (Smith, 2018). According to Smith (2018), weight decay does not need to be finer than one significant figure of precision and is best explored starting at 0 as a baseline and spanning 1e-5 to 1e-3.
#### Optimal Hyperparameter Values ####
From the evaluated configurations the following hyperparameter set achieved the lowest error and was selected as the baseline model for subsequent cross-validation and impact analyses.

| Hyperparameter | Search Space                                     | Optimal Value |
| -------------- | ------------------------------------------------ | ------------- |
| hidden_layers  | (4,), (8,), (8, 8), (16, 8), (16, 16), (8, 8, 8) | (16, 16)      |
| activation     | relu, leakyrelu, tanh, sigmoid                   | sigmoid       |
| learning_rate  | 1e-2, 1e-3, 1e-4                                 | 1e-2          |
| batch_size     | 32, 128, 512, 2048                               | 32            |
| weight_decay   | 0, 1e-5, 1e-4, 1e-3                              | 1e-4          |

This configuration was selected because it minimized the RMSE and stand deviation of RMSE across all three target variables production rate, growth rate, and death rate. The standard error of RMSE was also considered to assess the variability in prediction error, helping ensure that the selected configuration provided consistent performance across the targets. This set of hyperparameters was therefore used as the baseline for the subsequent cross-validation and sensitivity analyses, allowing the influence of individual hyperparameters to be investigated while keeping the remaining parameters fixed.
### Model Evaluation ###
To evaluate how the selected optimal hyperparameters perform in the neural network, 4-fold cross-validation was performed.
#### Cross-Validation Error ####
Table 2 summarizes the mean and standard deviation of the Root Mean Squared Error (RMSE) and normalized RMSE (NRMSE) across all four folds for each target kinetic rate.

| Target                                   | RMSE_Mean | RMSE_Std | NRMSE_Mean | NRMSE_Std |
| ---------------------------------------- | --------- | -------- | ---------- | --------- |
| Specific Death Rate [d⁻¹]                | 0.00325   | 1.25e-05 | 0.2904     | 0.0254    |
| Specific Growth Rate [d⁻¹]               | 0.02637   | 0.00032  | 0.3980     | 0.0036    |
| Specific Production Rate [pg cell⁻¹ d⁻¹] | 2.4705    | 0.0283   | 0.4638     | 0.0029    |

Note: Full unrounded values can be found in tables/table_4fold_cv_summary.csv

The error values for each fold of each parameter can be found in tables/table_4fold_cv_results.csv

NRMSE provides a direct comparison of the predictions which is needed because the three target variables span difference units and magnitudes.
•	The specific death rate achieved the lowest normalized error (NRMSE = 0.2904+/-0.0254) though it exhibits higher fold to fold variance relative to its mean compared to the other two rates.
•	The specific growth rate (NRMSE = 0.4059+/-0.0069) and specific production rate (NRMSE = 0.4638+/-0.0029) showed small standard deviations across folds.

#### Training and Validation Loss ####
Figure 1 illustrates the training loss and validation loss across all100 epochs for each of the four cross-validation folds.

<p align="center">
  <img src="figures/figure_4fold_learning_curves.png" alt="Four-Fold Cross-Validation Learning Curves" width="800">
</p>
<p align="center">
  <em>Figure 1: Learning curves obtained from four-fold cross-validation.</em>
</p>

Across all four folds, both the training and validation loss drop sharply after 10-15 epochs, then drop gradually between 20 and 30 epochs before plateauing around epoch 40. Neither curve continues to drop significantly past around epoch 40, confirming that 50 epochs is sufficient for full convergence.
In folds 2,3 and 4, the validation loss tracks the training loss very closely throughout training with very little divergence. While there is a gap between the validation and training loss for Fold 1, the gap remains constant which indicates the chosen design prevents overfitting.
### Hyperparameter Impact Analysis ###
To examine the impact of each hyperparameter individually on model error, an analysis was conducted using 3-foled cross-validation while changing one hyperparameter at a time. Four hyperparameters were fixed at their optimal baseline value while 5 different values were compared for the target hyperparameter. Fold-level and aggregated metrics (RMSE and NRMSE) are recorded in tables/table_hyperparameter_sensitivity_raw.csv and tables/table_hyperparameter_sensitivity_summary.csv
#### Hidden Layers ####
Five hidden layer architectures were compared: (4,), (16,), (16,16), (16,16,16) and (32,32,32).

<p align="center">
  <img src="figures/figure_hidden_layers_sensitivity.png" alt="Hidden Layers Sensitivity Analysis" width="800">
</p>
<p align="center">
  <em>Figure 2: Effect of hidden layers on mean NRMSE.</em>
</p>

A single hidden layer with 4 neurons resulted in the highest error and in a large fold-to-fold variance across all three targets. The error was specifically notable for the specific production rate (NRMSE = 0.72) and the specific growth rate (NRMSE = 0.69). Increasing to 16 neurons resulted in a substantial decrease in error (NRMSE = 0.50 and 0.45, respectively).
Transitioning to the two-layer architecture further dropped the error sharply across all targets. NRMSE was approximately 0.46 for the specific production rate, 0.39 for the growth rate, and 0.29 for the death rate. Expanding further yielded nearly identical accuracy before a slight increase in error occurs at (32,32) indicating that more complex architecture in the model has high costs for diminishing rewards. Therefore, there would be higher computational time 
#### Activation ####
Evaluating the influence of 4 different activation functions on the model (sigmoid, tanh, relu and leakyrelu) demonstrated that model performance is only mildly influenced by the activation when the other hyperparameters are optimized.

<p align="center">
  <img src="figures/figure_activation_sensitivity.png" alt="Activation Function Sensitivity Analysis" width="800">
</p>
<p align="center">
  <em>Figure 3: Effect of activation function on mean NRMSE.</em>
</p>

Sigmoid achieved the lowest Mean NRMSE across all three targets (approximately 0.462 for production rate, 0.397 for growth rate and 0.293 for the death rate), just barely outperforming the other three activations. This may therefore be a suitable activation function for modelling biological systems where processes change incrementally. Similarly, however, if the inputs are either very large or small then the sigmoid function can experience issues with vanishing gradients; potentially resulting in a slower rate of training (Glorot & Bengio, 2010). As there was only slight variation in performance between different activation functions, it appears that the type of activation function used was less significant than the overall set of hyperparameters.
#### Learning Rate ####
Five learning rates were tested (0.0001, 0.001, 0.01, 0.05 and 0.1) and produced a U-shaped error curve centred around 0.01 for all three target variables.

<p align="center">
  <img src="figures/figure_learning_rate_sensitivity.png" alt="Learning Rate Sensitivity Analysis" width="800">
</p>
<p align="center">
  <em>Figure 4: Effect of learning rate on mean NRMSE.</em>
</p>

The smallest learning rate (0.0001) shows the highest error for all three rates. This is due to weight updates being too small resulting in underfitting and non-convergence. The NRMSE was approximately 0.65 for the specific production rate, 0.63 for the growth rate and 0.36 for the death rate.
The optimal regime was between 0.001 and 0.01. Increasing the learning rate to 0.001 caused the error to drop sharply ( mean NRMSE = 0.465, 0.410, 0.300 for production, growth, and death rate respectively) and the minimum error was reached at a learning rate of 0.01 (mean NRMSE = 0.460 for production rate, 0.391 for growth rate and 0.295 for death rate).
Pushing past this optimal regime caused the error to climb for all target rates, reflecting weight updates are overshooting and causing oscillations.
#### Batch Size ####
Batch size, similar to activation, had minimal impact on the model error. Batch size was varied across 8, 16, 32, 64 and 128.

<p align="center">
  <img src="figures/figure_batch_size_sensitivity.png" alt="Batch Size Sensitivity Analysis" width="800">
</p>
<p align="center">
  <em>Figure 5: Effect of batch size on mean NRMSE.</em>
</p>

For the range of examined values of batch size there was very little influence on the NRMSE of the model.  The smallest batch size showed slightly a slightly higher mean NRMSE than larger batch sizes for all three rates. While larger batch sizes had marginally lower mean NRMSE values there was a slight increase in mean NRMSE of specific production rate in the largest batch size when compared to the one before it and an increase in specific growth rate mean NRMSE beyond 32. Regardless, the low difference in mean NRMSE between batch sizes greater than 8 signify that the batch size can be selected primarily to reduce computation costs without sacrificing accuracy. Hence with future models using a batch size of 64 or 128 would be more advantageous.
#### Weight Decay ####
The optimal baseline weight decay of 1e-4 was compared with values of 1e-5, 1e-3, 1e-2 and 0.1.

<p align="center">
  <img src="figures/figure_weight_decay_sensitivity.png" alt="Weight Decay Sensitivity Analysis" width="800">
</p>
<p align="center">
  <em>Figure 6: Effect of weight decay on mean NRMSE.</em>
</p>

For weight decay, the RMSE remained relatively consistent across values ranging from 1e-5 to 1e-3. However, a noticeable increase in RMSE occurred as the weight decay approached 1e-1. This suggests that excessive weight decay can negatively affect model performance by imposing too much regularization, penalizing larger network weights and potentially limiting the model's ability to capture complex relationships within the data. Furthermore, the lack of change in RMSE as weight decay decrease indicates that possibly making weight decay go to zero, may help simplify the model, without creating too much change.
### Next Steps ###
In the current model, computational resources limit optimization, validation and the error influence analysis. With greater computational resources, the search and validation workflow could be expanded.
The train-test split used during the initial optimal hyperparameter selection could be replaced with cross-validation, specifically a higher fold cross-validation such as a 4-fold or even 5-fold. In this way, each hyperparameter candidate combination can be evaluated across multiple splits to prevent selection bias and yield more generalized estimates on test folds.
The sensitivity analysis demonstrated that hidden_layers and learning_rate have the greatest impact on model error and accuracy. It would therefore be beneficial to perform a concentrated multi-dimensional search around these hyperparameters to further investigate their impact and to determine more precisely their optimal values.
Another option could be to increase the number of epochs (from 50 to 100 for example). This would allow the use of smaller learning rates for full convergence without the risk of overfitting and would result in the reduction or prediction variance.
### Polynomial Regression Model Comparison ###
The neural network model was compared against a classic polynomial regression model across all three kinetic rate targets to compare to difference in test performance. 

Side-by-Side Performance Comparison

| Target Variable             | Metric | Polynomial Regression | Fully Connected Neural Network |
| --------------------------- | ------ | --------------------- | ------------------------------ |
| Specific Growth Rate        | RMSE   | 0.02661               | 0.02637                        |
|                             | NRMSE  | 0.3971                | 0.3980                         |
| Specific Death Rate         | RMSE   | 0.00328               | 0.00325                        |
|                             | NRMSE  | 0.2736                | 0.2904                         |
| Specific Production Rate    | RMSE   | 2.5782                | 2.4705                         |
|                             | NRMSE  | 0.4828                | 0.4638                         |

The fully connected neural network outperformed the polynomial regression on Specific Production Rate and Specific Growth Rate. On Specific Death Rate, the neural network achieved a slightly lower RMSE while the polynomial regression achieved a lower NRMSE. However, given the higher standard deviation associated with the Specific Death Rate, both models perform roughly comparatively.
A polynomial regression has significantly lower computational requirements and trains rapidly. This implies that using a standard polynomial model should be probably considered over the neural work made here for the as for mentioned reasons. However, as the number of features and targets increases, higher-degree polynomial regressions struggle to cleanly predict the three kinetic rates simultaneously while maintaining low overall error, perhaps using a neural network would be more advantageous.
## References ##
Glorot, X., & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. Proceedings of the Thirteenth International Conference on Artificial Intelligence and Statistics, 9, 249–256.

Krogh, A., & Hertz, J. A. (1991). A simple weight decay can improve generalization. Advances in Neural Information Processing Systems, 4, 950–957.

Smith, L. N. (2018). A disciplined approach to neural network hyper-parameters: Part 1 -- learning rate, batch size, momentum, and weight decay. arXiv preprint arXiv:1803.09820.

Yu, T., & Zhu, H. (2020). Hyper-parameter optimization: A review of algorithms and applications. arXiv preprint arXiv:2003.05689.

Zhang, G., Wang, C., Xu, B., & Grosse, R. (2018). Three mechanisms of weight decay regularization. arXiv preprint arXiv:1810.12281.

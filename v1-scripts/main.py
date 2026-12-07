from src.preproc import *
from src.utils import *
import argparse
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
import pickle
from config import *


parser = argparse.ArgumentParser(description='Train and validate a given model', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('-m', '--model', type=str, help='model to use')
parser.add_argument('-e', '--n_estimators', nargs='+', default=[100], type=int, help='number of estimators for the Random Forest model')
parser.add_argument('-d', '--max_depth', nargs='+', type=int, default=[None], help='maximum depth for RF and GB')
parser.add_argument('-lr', '--learning_rate', nargs='+', type=float, default=[.1], help='learning rate (for GB)')
parser.add_argument('-l2', '--l2_regularization', nargs='+', type=float, default=[0], help='l2 regularization (for GB)')
parser.add_argument('-v', '--verbose', action='count', default=0, help='verbosity -v, -vv')
parser.add_argument('-g', '--graphics', action='store_true', default=False, help='visualize prediction results')
parser.add_argument('-hl', '--hidden_layer_sizes', nargs='+', type=int, default=[100], help='hidden layer sizes for the MLPerceptron')
parser.add_argument('-i', '--max_iter', type=int, default=200, help='max iterations for the MLPerceptron')
parser.add_argument('-a', '--alpha', nargs='+', default=[.5], type=float, help='regularization parameter for Ridge Regression')
parser.add_argument('-p', '--pickle', action='store_true', help='pickle trained model')
parser.add_argument('-s', '--submission', action='store_true', help='save submission file as csv')
args = vars(parser.parse_args())


if __name__ == '__main__':

    ## 1. Load data
    data = load_data('data/train.csv')
    X, y = target_label_split(data)

    ## 2. Choose model
    match args['model']:
        case 'LinearRegression' | 'LR':
            model = LinearRegression()
            param_grid = {}
        case 'RandomForest' | 'RF':
            can_impute = True
            model = RandomForestRegressor(random_state=42)
            param_grid = {'n_estimators': args['n_estimators'], 'max_depth': args['max_depth']}
        case 'MLPerceptron' | 'MLP':
            model = MLPRegressor(random_state=42)
            param_grid = {'hidden_layer_sizes': [args['hidden_layer_sizes']], 'max_iter': [args['max_iter']]}
        case 'Ridge' | 'R':
            model = Ridge(alpha=args['alpha'], random_state=42)
            param_grid = {'alpha': args['alpha']}
        case 'Gradient Boosting' | 'GB':
            can_impute = True
            model = HistGradientBoostingRegressor(random_state=42)
            param_grid = {'max_depth': args['max_depth'], 'learning_rate': args['learning_rate'], 'l2_regularization': args['l2_regularization']}
        case _:
            raise ValueError('Model not implemented')
        
    ## 3. Preprocess data
    fns = [one_hot, drop, convert_types]
    if not can_impute:
        fns.append(impute)
    X = pipeline(X, fns, onehot_cols=TO_ENCODE, drop_cols=TO_DROP, impute_cols=TO_IMPUTE)

    ## 4. Tune hyperparameters
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=45)
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, scoring='neg_root_mean_squared_error', verbose=args['verbose'], error_score='raise')
    grid_search.fit(X_train, y_train)
    print(f'Train RMSE = {-grid_search.best_score_: .2f}')
    print(f'Best parameters = {grid_search.best_params_}')
    model = grid_search.best_estimator_

    ## 5.Predict and visualize
    y_pred = model.predict(X_test)
    print(f'Test RMSE = {root_mean_squared_error(y_test, y_pred): .2f}')
    if args['graphics']:
        compare(y_test, pd.DataFrame(y_pred), y_test.index, x_label='House Id')

    ## 6. Train on the whole dataset, run on unseen data, and save predictions
    if args['submission']:
        model.fit(X, y)
        X_unseen = load_data('data/test.csv')
        X_unseen = pipeline(X_unseen, [one_hot, drop, convert_types, impute], onehot_cols=TO_ENCODE, drop_cols=TO_DROP, impute_cols=TO_IMPUTE)
        y_unseen = pd.DataFrame(model.predict(X_unseen), index=X_unseen.index, columns=['SalePrice'])
        y_unseen.to_csv('data/submission.csv', index_label='Id')

    ## 7. Pickle and save model
    if args['pickle']:
        with open('trained_model.pkl', 'bw') as file:
            pickle.dump(model, file=file)

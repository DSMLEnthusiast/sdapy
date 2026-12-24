# Fixed-support Kalman calibration for `SparseODE`

## Scope

Use caller-supplied training data to discover the equation, separate validation
measurements to tune coefficients, and untouched test data to compare open-loop
trajectories. Support first- and second-order polynomial ODEs, including known
forcing. Do not change derivative estimation or existing fit defaults.

## Design and implementation

1. Add opt-in calibration on a fitted `SparseODE`. Return a calibrated copy
   and filter diagnostics. Never pass test data to calibration or use the
   calibration batch to select terms. A forward-selection fit needs separate
   selection-validation data within the discovery portion.
2. Freeze the fitted nonzero coefficient mask and append its coefficient
   values to the EKF state. Observe state for order one and position for
   order two. Require explicit physical initial conditions and covariance
   settings. Coefficients have constant dynamics and zero process noise.
3. Integrate the dynamics and transition sensitivities between observations.
   Interpolate known forcing linearly; compute sensitivities from the
   polynomial term powers. Use linear solves and Joseph-form covariance
   updates. Reject invalid inputs and report numerical failures without
   changing the original model.
4. Document how to interpret innovations, parameter uncertainty, and
   open-loop test error. Demonstrate the full split in the ODE notebook.

## Validation

Exercise first-order and forced second-order coefficient recovery, fixed
support, polynomial sensitivities at zero, invalid inputs, numerical failures,
and covariance diagnostics. Compare baseline and calibrated open-loop test
error under identical conditions. Execute the notebook and run Pixi tests,
lint, and formatting checks.

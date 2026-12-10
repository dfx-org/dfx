// Copyright (c) 2016-     University of Oxford (Atilim Gunes Baydin <gunes@robots.ox.ac.uk>)
// and other contributors, see LICENSE in root of repository.
//
// BSD 2-Clause License. See LICENSE in root of repository.

namespace Tests

open NUnit.Framework
open Dfx
open Dfx.Compose
open Dfx.Model
open Dfx.Data
open Dfx.Optim

[<TestFixture>]
type TestOptim () =
    do dfx.seed(123)
    let n, din, dout = 64, 100, 10
    let inputs  = dfx.randn([n; din])
    let targets = dfx.randn([n; dout])
    let dataset = TensorDataset(inputs, targets)
    let dataloader = dataset.loader(8, shuffle=true)

    let rosenbrock (x:Tensor) = 
        let x, y = x[0], x[1]
        (1. - x)**2 + 100. * (y - x**2)**2

    [<Test>]
    member _.TestOptimizerStep () =
        let net = Linear(din, dout)
        let optimizer = SGD(net)
        let step0 = optimizer.stateStep
        let step0Correct = 0
        net.reverseDiff()
        let y = net.forward(inputs)
        let loss = dfx.mseLoss(y, targets)
        loss.reverse()
        optimizer.step()
        let step1 = optimizer.stateStep
        let step1Correct = 1
        Assert.AreEqual(step0Correct, step0)
        Assert.AreEqual(step1Correct, step1)

    [<Test>]
    member _.TestOptimModelSGDStyle1 () =
        // Trains a linear regressor
        let net = Linear(din, dout)
        let lr, mom, epochs = 1e-2, 0.9, 250
        let optimizer = SGD(net, lr=dfx.tensor(lr), momentum=dfx.tensor(mom), nesterov=true)
        for _ in 0..epochs do
            for _, inputs, targets in dataloader.epoch() do
                net.reverseDiff()
                let y = net.forward(inputs)
                let loss = dfx.mseLoss(y, targets)
                loss.reverse()
                optimizer.step()
        let y = net.forward inputs
        Assert.True(targets.allclose(y, 0.1, 0.1))

    [<Test>]
    member _.TestOptimModelSGDStyle2 () =
        // Trains a linear regressor
        let net = Linear(din, dout)
        let lr, mom, epochs = 1e-2, 0.9, 250
        optim.sgd(net, dataloader, dfx.mseLoss, lr=dfx.tensor(lr), momentum=dfx.tensor(mom), nesterov=true,  threshold=1e-4, epochs=epochs)
        let y = net.forward inputs
        Assert.True(targets.allclose(y, 0.1, 0.1))

    [<Test>]
    member _.TestOptimModelSGDStyle3 () =
        // Trains a linear regressor
        let net = Linear(din, dout)
        let lr, epochs = 1e-1, 250
        for _ in 0..epochs do
            for _, inputs, targets in dataloader.epoch() do
                let loss p = net.asFunction p inputs |> dfx.mseLoss targets
                let g = dfx.grad loss net.parametersVector
                net.parametersVector <- net.parametersVector - lr * g

        let y = net.forward inputs
        Assert.True(targets.allclose(y, 0.1, 0.1))

    [<Test>]
    member _.TestOptimModelAdamStyle1 () =
        // Trains a linear regressor
        let net = Linear(din, dout)
        let lr, epochs = 1e-2, 50
        let optimizer = Adam(net, lr=dfx.tensor(lr))
        for _ in 0..epochs do
            for _, inputs, targets in dataloader.epoch() do
                net.reverseDiff()
                let y = net.forward(inputs)
                let loss = dfx.mseLoss(y, targets)
                loss.reverse()
                optimizer.step()
                // printfn "%A" (float loss)
        let y = net.forward inputs
        Assert.True(targets.allclose(y, 0.1, 0.1))

    [<Test>]
    member _.TestOptimModelAdamStyle2 () =
        // Trains a linear regressor
        let net = Linear(din, dout)
        let lr, epochs = 1e-2, 50
        optim.adam(net, dataloader, dfx.mseLoss, lr=dfx.tensor(lr), threshold=1e-4, epochs=epochs)
        let y = net.forward inputs
        Assert.True(targets.allclose(y, 0.1, 0.1))

    [<Test>]
    member _.TestOptimFunSGD () =
        let x0 = dfx.tensor([1.5, 1.5])
        let lr, momentum, iters, threshold = 1e-3, 0.5, 1000, 1e-3
        let fx, x = optim.sgd(rosenbrock, x0, lr=dfx.tensor(lr), momentum=dfx.tensor(momentum), nesterov=true, iters=iters, threshold=threshold)
        let fxOpt = dfx.tensor(0.)
        let xOpt = dfx.tensor([1., 1.])
        Assert.True(fxOpt.allclose(fx, 0.1, 0.1))
        Assert.True(xOpt.allclose(x, 0.1, 0.1))

    [<Test>]
    member _.TestOptimFunAdam () =
        let x0 = dfx.tensor([1.5, 1.5])
        let lr, iters, threshold = 1., 1000, 1e-3
        let fx, x = optim.adam(rosenbrock, x0, lr=dfx.tensor(lr), iters=iters, threshold=threshold)
        let fxOpt = dfx.tensor(0.)
        let xOpt = dfx.tensor([1., 1.])
        Assert.True(fxOpt.allclose(fx, 0.1, 0.1))
        Assert.True(xOpt.allclose(x, 0.1, 0.1))        

    [<Test>]
    member _.TestOptimModelStopsAfterEpochs () =
        // The loss decreases at every step, so every step is a new minimum. Training must still stop after
        // exactly the requested number of epochs.
        for epochs in [0; 1; 3] do
            let net = Linear(din, dout)
            let mutable steps = 0
            let loss (t:Tensor) (o:Tensor) =
                steps <- steps + 1
                dfx.mseLoss(o, t) * 0 + (1000. - float steps)
            optim.sgd(net, dataloader, loss, epochs=epochs, print=false)
            Assert.AreEqual(epochs * dataloader.length, steps)

    // The derivative of the loss after three steps with respect to the learning rate, by forward-mode differentiation and by a
    // central difference. The second input is always 0, so the gradient of its weight is 0 at every step.
    member _.LearningRateHypergradient(combo: ComboInfo, makeOptimizer: Model -> Tensor -> Optimizer) =
        let x = combo.tensor([[1.; 0.]; [2.; 0.]; [3.; 0.]])
        let y = combo.tensor([[1.]; [2.]; [3.]])
        let lossAfterSteps (lr: Tensor) =
            let model = Linear(2, 1)
            model.parametersVector <- combo.tensor([0.5; -0.5; 0.1])
            let optimizer = makeOptimizer model lr
            for _ in 1 .. 3 do
                model.reverseDiff()
                let loss = (model.forward(x) - y).pow(2).mean()
                loss.reverse()
                optimizer.step()
            (model.forward(x) - y).pow(2).mean()
        let lr = combo.tensor(0.1)
        let loss = lossAfterSteps (lr.forwardDiff(combo.tensor(1.)))
        // Differentiating does not change the value of the loss
        Assert.AreEqual((lossAfterSteps lr).toDouble(), loss.primal.toDouble())
        let h = 1e-6
        let difference = (lossAfterSteps (lr + h) - lossAfterSteps (lr - h)) / (2. * h)
        loss.derivative, difference

    [<Test>]
    member t.TestOptimSGDHypergradient () =
        for combo in Combos.FloatingPointExcept16s |> List.filter (fun c -> c.dtype = Dtype.Float64) do
            use _holder = dfx.useConfig(combo.dtype, combo.device, combo.backend)
            let hypergradient, difference = t.LearningRateHypergradient(combo, fun model lr -> SGD(model, lr=lr))
            Assert.True(hypergradient.allclose(difference, 1e-5, 1e-8))

    [<Test>]
    member t.TestOptimAdamHypergradient () =
        // The running average of the squared gradient of the second weight is 0, where the square root has no derivative
        for combo in Combos.FloatingPointExcept16s |> List.filter (fun c -> c.dtype = Dtype.Float64) do
            use _holder = dfx.useConfig(combo.dtype, combo.device, combo.backend)
            let hypergradient, difference = t.LearningRateHypergradient(combo, fun model lr -> Adam(model, lr=lr))
            Assert.False(hypergradient.hasnan())
            Assert.True(hypergradient.allclose(difference, 1e-5, 1e-8))

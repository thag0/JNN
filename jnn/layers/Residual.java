package jnn.layers;

import jnn.core.JNNutils;
import jnn.core.Parameter;
import jnn.core.tensor.Tensor;

/**
 * Experimental
 */
public class Residual extends Layer {

    private Layer[] main;
    private Layer[] skip;

    private int[] shapeIn;
    private int[] shapeOut;

    public Tensor _output;
    public Tensor _gradInput;

    private Parameter[] allParams = {};

    public Residual(Layer[] main, Layer[] skip) {
        this.main = JNNutils.validateNonNull(main, "main == null");
        this.skip = JNNutils.validateNonNull(skip, "skip == null");

        if (this.main.length == 0) {
            throw new IllegalArgumentException(
                "\nO caminho principal do bloco residual não pode ser vazio."
            );
        }
    }

    public Residual(Layer... main) {
        this(main, new Layer[0]);
    }

    @Override
    public void build(int[] shape) {
        JNNutils.validateNonNull(shape, "shape == null");

        int[] shapeMain = buildBranch(main, shape);
        int[] shapeSkip = buildBranch(skip, shape);

        if (!JNNutils.arrayComp(shapeMain, shapeSkip)) {
            throw new IllegalArgumentException(
                "\nOs ramos do bloco residual produzem saídas de formato diferente: " +
                " principal: " + JNNutils.arrayStr(shapeMain) + ", atalho " + JNNutils.arrayStr(shapeSkip)
            );
        }

        shapeIn = shape.clone();
        shapeOut = shapeMain.clone();

        _output    = addBuffer("output", shapeOut);
        _gradInput = addBuffer("grad input", shapeIn);

        _treinable = true;
        _built     = true;
        
        allParams = params();// evitar chamar várias vezes, principalmente no zeroGrad()
    }

    private int[] buildBranch(Layer[] branch, int[] shape) {
        int[] outShape = shape.clone();

        for (Layer layer : branch) {
            if (layer.isBuilt()) {
                if (!JNNutils.arrayComp(layer.shapeIn(), outShape)) {
                    throw new IllegalArgumentException(
                        "\nA camada " + layer.name() + " já está construída com uma entrada incompatível." +
                        "\nEsperado: " + JNNutils.arrayStr(outShape) + 
                        ", recebido: " + JNNutils.arrayStr(layer.shapeIn())
                    );
                }
            } else {
                layer.build(outShape);
            }

            outShape = layer.shapeOut();
        }

        return outShape;
    }

    @Override
    public void initParams() {
        validateBuild();

        for (Layer layer : main) layer.initParams();
        for (Layer layer : skip) layer.initParams();
    }

    @Override
    public void fitToBatch(int batchSize) {
        for (Layer layer : main) layer.fitToBatch(batchSize);
        for (Layer layer : skip) layer.fitToBatch(batchSize);

        _output    = addBuffer("output",     withBatch(shapeOut, batchSize));
        _gradInput = addBuffer("grad input", withBatch(shapeIn,  batchSize));

        this.batchSize = batchSize;
    }

    private int[] withBatch(int[] shape, int batchSize) {
        if (batchSize == 0) return shape;

        int n = shape.length;
        int[] s = new int[n + 1];
        s[0] = batchSize;
        System.arraycopy(shape, 0, s, 1, n);
    
        return s;
    }

    private void zeroAllOutputs() {
        for (Layer layer : main) layer.output().zero();
        for (Layer layer : skip) layer.output().zero();
        _output.zero();
    }

    @Override
    public Tensor forward(Tensor x) {
        validateBuild();
        validateShapes(x.shape(), shapeIn);

        int lotes = (x.numDim() == shapeIn.length + 1) ? x.lenDim(0) : 0;
        if (lotes != batchSize) fitToBatch(lotes);

        zeroAllOutputs();

        Tensor outMain = x;
        for (Layer layer : main) {
            outMain = layer.forward(outMain);
        }

        Tensor outSkip = x.contiguous();
        for (Layer layer : skip) {
            outSkip = layer.forward(outSkip);
        }

        _output.add(outMain);
        _output.add(outSkip);

        return _output;
    }

    private void zeroAllGradInputs() {
        for (Layer layer : main) layer.gradInput().zero();
        for (Layer layer : skip) layer.gradInput().zero();
        _gradInput.zero();
    }

    @Override
    public Tensor backward(Tensor g) {
        validateBuild();

        zeroAllGradInputs();

        Tensor gradMain = g;
        for (int i = main.length-1; i >= 0; i--) {
            gradMain = main[i].backward(gradMain);
        }
        
        Tensor gradSkip = g;
        for (int i = skip.length-1; i >= 0; i--) {
            gradSkip = skip[i].backward(gradSkip);
        }

        _gradInput.add(gradMain);
        _gradInput.add(gradSkip);

        return _gradInput;
    }

    @Override
    public void zeroGrad() {
        validateBuild();

        for (Parameter param : allParams) {
            param.grad.zero();
        }

        // desse jeito não tava dando certo
        // ainda não sei o motivo

        // for (Layer layer : main) if (layer.isTreinable()) layer.zeroGrad();
        // for (Layer layer : skip) if (layer.isTreinable()) layer.zeroGrad();
    }

    @Override
    public Tensor output() {
        validateBuild();
        return _output;
    }

    @Override
    public int[] shapeIn() {
        validateBuild();
        return shapeIn.clone();
    }

    @Override
    public int[] shapeOut() {
        validateBuild();
        return shapeOut.clone();
    }

    @Override
    public Parameter[] params() {
        validateBuild();

        if (allParams.length != 0) return allParams;

        Parameter[] params = {};

        for (Layer layer : main) {
            if (layer.isTreinable()) {
                Parameter[] parameters = layer.params();
                for (int i = 0; i < parameters.length; i++) {
                    params = JNNutils.addToArray(params, parameters[i]);
                }
            }
        }
        
        for (Layer layer : skip) {
            if (layer.isTreinable()) {
                Parameter[] parameters = layer.params();
                for (int i = 0; i < parameters.length; i++) {
                    params = JNNutils.addToArray(params, parameters[i]);
                }
            }
        }

        return params;
    }

    @Override
    public int numParams() {
        validateBuild();

        int p = 0;
        
        for (Parameter param : allParams) {
            p += param.weight.len();
        }

        return p;
    }

    @Override
    public boolean hasBias() {
        return false;
    }

    @Override
    public void train() {
        for (Layer layer : main) layer.train();
        for (Layer layer : skip) layer.train();
    }
    
    @Override
    public void eval() {
        for (Layer layer : main) layer.eval();
        for (Layer layer : skip) layer.eval();
    }

    @Override
    public long sizeBytes() {
        long tamVars = super.sizeBytes();

        tamVars += _output.sizeBytes();
        tamVars += _gradInput.sizeBytes();

        for (Layer layer : main) tamVars += layer.sizeBytes();
        for (Layer layer : skip) tamVars += layer.sizeBytes();

        return tamVars;
    }

    public Layer[] main() {
        validateBuild();
        return main;
    }

    public Layer[] skip() {
        validateBuild();
        return skip;
    }

}
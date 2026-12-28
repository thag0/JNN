package jnn.io.seriais.camadas;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

import jnn.io.seriais.SerialBase;
import jnn.io.seriais.SerialLayer;
import jnn.layers.Layer;
import jnn.layers.Residual;

public class SerialResidual extends SerialBase implements SerialLayer<Residual> {

    private LayerSerializer ls;

    public SerialResidual(LayerSerializer ls) {
        this.ls = ls;
    }

    @Override
    public void serialize(Residual layer, DataOutputStream dos) throws IOException {
        write(dos, layer.name());
        write(dos, layer.shapeIn());

        writeBranch(dos, layer.main());
        writeBranch(dos, layer.skip());
    }

    private void writeBranch(DataOutputStream dos, Layer[] layers) throws IOException {
        write(dos, layers.length);

        for (Layer layer : layers) {
            ls.serialize(layer, dos);
        }
    }

    @Override
    public Residual read(DataInputStream dis) throws IOException {
        int[] shapeIn = readIntArray(dis);

        Layer[] main = readBranch(dis);
        Layer[] skip = readBranch(dis);

        Residual residual = new Residual(main, skip);
        residual.build(shapeIn);

        return residual;
    }

    private Layer[] readBranch(DataInputStream dis) throws IOException {
        int len = readInt(dis);

        if (len < 0) {
            throw new IOException("\nQuantidade inválida de camadas: " + len);
        }

        Layer[] layers = new Layer[len]; 

        for (int i = 0; i < len; i++) {
            String name = readString(dis);
            layers[i] = ls.read(dis, name);
        }

        return layers;
    }

    @Override
    public String name() {
        return "residual";
    }

    @Override
    public Class<Residual> type() {
        return Residual.class;
    }
    
}

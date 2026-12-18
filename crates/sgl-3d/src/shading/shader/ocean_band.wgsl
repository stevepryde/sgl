    {
        let band=$INDEXu;
        let wavelength=period/$RADIUS.;
        if band<options.x && 2.*interval<wavelength {
            let weight = 1.-smoothstep(0.25,0.5,interval/wavelength);
            let at = fract((p.xz+tile.xy)/period)*$SIDE.;
            let cell = vec2u(at) % $SIDEu;
            let value = $FIELD_bilinear(band*($SIDEu*$SIDEu),cell,fract(at));
            displacement += weight*value.displacement;
            gradient += weight*value.gradient;
        }
        period/=$RATIO.;
    }

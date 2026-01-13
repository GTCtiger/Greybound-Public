#version 450
layout(location=0) in
vec2 vUV;
layout(location=0) out
vec4 outColor;
layout(set=0, binding=0) uniform sampler2D src;
void main()
{
    vec3 color = texture(src, vUV).rgb;

    color = pow(color, vec3(1.0/1.75));     // gamma encode

    outColor = vec4(color, 1.0);
}

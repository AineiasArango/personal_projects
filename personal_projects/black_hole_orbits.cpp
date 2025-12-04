#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <vector>
#include <iostream>
#define _USE_MATH_DEFINES
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------- Physical constants ----------------
static const double c = 299792458.0;
static const double G = 6.67430e-11;

// ---------------- Shaders ----------------
// Add u_color and u_pointSize so each object can choose color and size
const char* vertexShaderSource = "#version 330 core\n"
"layout (location = 0) in vec3 aPos;\n"
"uniform mat4 u_MVP;\n"
"uniform vec2 u_pos_world;\n"
"uniform float u_pointSize;\n"
"void main(){\n"
"   vec3 world = vec3(aPos.xy + u_pos_world, aPos.z);\n"
"   gl_Position = u_MVP * vec4(world, 1.0);\n"
"   gl_PointSize = u_pointSize;\n"
"}\n";

const char* fragmentShaderSource = "#version 330 core\n"
"out vec4 FragColor;\n"
"uniform vec3 u_color;\n"
"void main(){\n"
"   FragColor = vec4(u_color, 1.0);\n"
"}\n";

// ---------------- State / Params ----------------
struct State { double r, phi, pr; };
struct Params {
    double mu;     // GM/c^2
    double L;      // angular mom per unit energy (null) or per unit rest mass (timelike)
    double eps;    // 0=null (photon), 1=timelike (star)
    double E;      // energy constant: photons only set relative scale; stars: >=1 typically
};

// RHS using unified effective potential: V = (1-2mu/r) * (eps + L^2/r^2)
static inline State rhs(const State& s, const Params& p){
    const double r  = s.r;
    const double L  = p.L;
    const double mu = p.mu;

    State ds;
    ds.r   = s.pr;
    ds.phi = L / (r*r);
    // dV/dr = f' g + f g' with f=1-2mu/r, f' = 2mu/r^2; g = eps + L^2/r^2, g' = -2 L^2 / r^3
    const double f  = 1.0 - 2.0*mu/r;
    const double fp = 2.0*mu/(r*r);
    const double g  = p.eps + (L*L)/(r*r);
    const double gp = -2.0*(L*L)/(r*r*r);
    const double dV = fp*g + f*gp;
    ds.pr  = -0.5 * dV;
    return ds;
}

static inline State rk4_step(const State& s, const Params& par, double h){
    const State k1 = rhs(s, par);
    const State s2 { s.r + 0.5*h*k1.r, s.phi + 0.5*h*k1.phi, s.pr + 0.5*h*k1.pr };
    const State k2 = rhs(s2, par);
    const State s3 { s.r + 0.5*h*k2.r, s.phi + 0.5*h*k2.phi, s.pr + 0.5*h*k2.pr };
    const State k3 = rhs(s3, par);
    const State s4 { s.r + h*k3.r,     s.phi + h*k3.phi,     s.pr + h*k3.pr };
    const State k4 = rhs(s4, par);
    return State{
        s.r   + (h/6.0)*(k1.r   + 2*k2.r   + 2*k3.r   + k4.r),
        s.phi + (h/6.0)*(k1.phi + 2*k2.phi + 2*k3.phi + k4.phi),
        s.pr  + (h/6.0)*(k1.pr  + 2*k2.pr  + 2*k3.pr  + k4.pr)
    };
}

// ---------------- Geometry helpers ----------------
static void buildCircle(float R, std::vector<GLfloat>& verts, int segments=240){
    verts.clear();
    verts.reserve((segments+2)*3);
    verts.push_back(0.0f); verts.push_back(0.0f); verts.push_back(0.0f);
    for(int i=0;i<=segments;++i){
        float a = float(i) * 2.0f * float(M_PI) / float(segments);
        verts.push_back(R*std::cos(a));
        verts.push_back(R*std::sin(a));
        verts.push_back(0.0f);
    }
}

// ---------------- Photon & Star containers ----------------
struct Ray {
    State s;
    Params P;           // eps=0, E normalized to 1
    double h;
    bool   alive;
    glm::vec3 color;
    float  pointSize;
};

struct Star {
    State s;
    Params P;           // eps=1, choose E (>=1 for unbound; <1 for bound)
    double h;
    bool   alive;
    glm::vec3 color;
    float  pointSize;   // from radius visual scaling
    double mass;        // for info / future physics
    double radius;      // meters, for visuals or checks (e.g., tidal disruption)
};

// ---------------- Spawners ----------------

// Photon from Cartesian pos + local launch angle alpha (relative to +radial)
static Ray spawnPhoton(const glm::dvec2& pos, double alpha, double mu, double h_step, glm::vec3 color, float size=6.0f){
    const double r0   = glm::length(pos);
    const double phi0 = std::atan2(pos.y, pos.x);
    // impact parameter b = L/E ; set E=1
    double L = r0 * std::sin(alpha) / std::sqrt(std::max(1.0 - 2.0*mu/r0, 1.0e-15));
    // null constraint: pr0^2 = E^2 - V, with eps=0 and E=1
    double inside = 1.0 - (1.0 - 2.0*mu/r0) * ( (L*L)/(r0*r0) );
    if(inside < 0.0) inside = 0.0;
    double pr0 = std::sqrt(inside);
    if(std::cos(alpha) < 0.0) pr0 = -pr0;

    Ray ray;
    ray.s = { r0, phi0, pr0 };
    ray.P = { mu, L, 0.0, 1.0 };
    ray.h = h_step;
    ray.alive = true;
    ray.color = color;
    ray.pointSize = size;
    return ray;
}

// Star from Cartesian pos + (L, E) + sign via alpha; mass & radius for visuals/flags
static Star spawnStar_LE(const glm::dvec2& pos, double L, double E, double alpha,
                         double mu, double h_step, double mass, double radius,
                         glm::vec3 color, float size_px=10.0f){
    const double r0   = glm::length(pos);
    const double phi0 = std::atan2(pos.y, pos.x);

    // timelike constraint: pr0^2 = E^2 - (1-2mu/r0)*(1 + L^2/r0^2)
    double inside = E*E - (1.0 - 2.0*mu/r0) * (1.0 + (L*L)/(r0*r0));
    if(inside < 0.0) inside = 0.0; // clamp if inconsistent
    double pr0 = std::sqrt(inside);
    if(std::cos(alpha) < 0.0) pr0 = -pr0;

    Star st;
    st.s = { r0, phi0, pr0 };
    st.P = { mu, L, 1.0, E };
    st.h = h_step;
    st.alive = true;
    st.color = color;
    st.pointSize = size_px;
    st.mass = mass;
    st.radius = radius;
    return st;
}

// ---------------- Mode switching ----------------
enum class Mode { Photon, Star };
static Mode gMode = Mode::Photon;

static void keyCallback(GLFWwindow* w, int key, int sc, int action, int mods){
    if(action == GLFW_PRESS){
        if(key == GLFW_KEY_1) gMode = Mode::Photon;
        if(key == GLFW_KEY_2) gMode = Mode::Star;
    }
}

// ---------------- Main ----------------
int main(){
    // Window / GL
    if(!glfwInit()){ std::cerr << "GLFW init failed\n"; return -1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_OPENGL_PROFILE,GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(800,800,"Photon / Star GR (RK4)",nullptr,nullptr);
    if(!window){ std::cerr << "Failed to create GLFW window\n"; glfwTerminate(); return -1; }
    glfwMakeContextCurrent(window);
    glfwSetKeyCallback(window, keyCallback);

    glewExperimental = GL_TRUE;
    if(glewInit()!=GLEW_OK){ std::cerr << "GLEW init failed\n"; return -1; }

    glViewport(0,0,800,800);
    glEnable(GL_PROGRAM_POINT_SIZE);

    // Shaders
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vs,1,&vertexShaderSource,nullptr);
    glCompileShader(vs);
    GLint ok=0; glGetShaderiv(vs, GL_COMPILE_STATUS, &ok);
    if(!ok){ char log[1024]; glGetShaderInfoLog(vs,1024,nullptr,log); std::cerr<<"VS error:\n"<<log<<'\n'; }

    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs,1,&fragmentShaderSource,nullptr);
    glCompileShader(fs);
    glGetShaderiv(fs, GL_COMPILE_STATUS, &ok);
    if(!ok){ char log[1024]; glGetShaderInfoLog(fs,1024,nullptr,log); std::cerr<<"FS error:\n"<<log<<'\n'; }

    GLuint prog = glCreateProgram();
    glAttachShader(prog,vs); glAttachShader(prog,fs); glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if(!ok){ char log[1024]; glGetProgramInfoLog(prog,1024,nullptr,log); std::cerr<<"Link error:\n"<<log<<'\n'; }
    glDeleteShader(vs); glDeleteShader(fs);

    GLint uMVPLoc    = glGetUniformLocation(prog,"u_MVP");
    GLint uPosWorld  = glGetUniformLocation(prog,"u_pos_world");
    GLint uColorLoc  = glGetUniformLocation(prog,"u_color");
    GLint uSizeLoc   = glGetUniformLocation(prog,"u_pointSize");

    // BH params / world units
    const double M_bh = 4.3e6 * 1.98847e30;
    const double mu   = G * M_bh / (c*c);
    const double r_s  = 2.0 * mu;

    const float extent_rs   = 60.0f;
    const float half_extent = float(r_s) * extent_rs;

    glm::mat4 proj = glm::ortho(-half_extent, +half_extent,
                                -half_extent, +half_extent,
                                -1.0f, 1.0f);
    glm::mat4 MVP = proj;

    // Circles (horizon, photon sphere)
    std::vector<GLfloat> circleBH, circlePS;
    buildCircle((float)r_s,       circleBH, 240);
    buildCircle((float)(3.0*mu),  circlePS, 240);

    GLuint vaoCircleBH, vboCircleBH, vaoCirclePS, vboCirclePS;
    glGenVertexArrays(1,&vaoCircleBH); glGenBuffers(1,&vboCircleBH);
    glBindVertexArray(vaoCircleBH);
    glBindBuffer(GL_ARRAY_BUFFER, vboCircleBH);
    glBufferData(GL_ARRAY_BUFFER, circleBH.size()*sizeof(GLfloat), circleBH.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,3*sizeof(float),(void*)0);
    glEnableVertexAttribArray(0);

    glGenVertexArrays(1,&vaoCirclePS); glGenBuffers(1,&vboCirclePS);
    glBindVertexArray(vaoCirclePS);
    glBindBuffer(GL_ARRAY_BUFFER, vboCirclePS);
    glBufferData(GL_ARRAY_BUFFER, circlePS.size()*sizeof(GLfloat), circlePS.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,3*sizeof(float),(void*)0);
    glEnableVertexAttribArray(0);

    glBindVertexArray(0); glBindBuffer(GL_ARRAY_BUFFER,0);

    // Shared point VAO
    GLuint pointVAO, pointVBO;
    glGenVertexArrays(1,&pointVAO);
    glGenBuffers(1,&pointVBO);
    glBindVertexArray(pointVAO);
    glBindBuffer(GL_ARRAY_BUFFER, pointVBO);
    const GLfloat pointVerts[3] = {0.0f,0.0f,0.0f};
    glBufferData(GL_ARRAY_BUFFER, sizeof(pointVerts), pointVerts, GL_STATIC_DRAW);
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,3*sizeof(float),(void*)0);
    glEnableVertexAttribArray(0);
    glBindVertexArray(0); glBindBuffer(GL_ARRAY_BUFFER,0);

    // Collections
    std::vector<Ray>  rays;
    std::vector<Star> stars;

    // Defaults
    const double h_photon = 2.0e8;   // affine step for photons
    const double h_star   = 1.0e9;   // proper-time step for stars (smaller near BH)

    // Seed some photons
    glm::dvec2 start = glm::dvec2(-40.0*r_s, 45.0*r_s);
    rays.push_back( spawnPhoton(start, -3.05, mu, h_photon, {1.0f,0.7f,0.2f}, 6.0f) );
    rays.push_back( spawnPhoton(start, -2.95, mu, h_photon, {0.2f,0.9f,1.0f}, 6.0f) );
    rays.push_back( spawnPhoton(start, -3.15, mu, h_photon, {0.9f,0.4f,1.0f}, 6.0f) );

    // Seed some stars (choose L and E; E>=1 for unbound, E<1 for bound)
    // Example: two unbound stars launched inward from +/- x with different L
    double Msun = 1.98847e30;
    double Rsun = 6.957e8;
    stars.push_back( spawnStar_LE({+55.0*r_s, 0.0},   5.0*r_s, 1.02, M_PI,     mu, h_star, 1.0*Msun, 1.0*Rsun, {0.9f,0.9f,0.2f}, 10.0f) );
    stars.push_back( spawnStar_LE({-55.0*r_s, 0.0},   7.0*r_s, 1.01, 0.0,      mu, h_star, 1.5*Msun, 1.2*Rsun, {0.2f,1.0f,0.3f}, 11.0f) );
    // Bound orbit example (try near-circular ~r~8mu if you tune E,L)
    stars.push_back( spawnStar_LE({0.0, +30.0*r_s},   8.0*mu,   0.97, -M_PI/2, mu, h_star, 0.8*Msun, 0.9*Rsun, {1.0f,0.4f,0.4f}, 9.0f) );

    // Main loop
    glClearColor(0.07f, 0.13f, 0.17f, 1.0f);
    while(!glfwWindowShouldClose(window)){
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(prog);
        glUniformMatrix4fv(uMVPLoc, 1, GL_FALSE, glm::value_ptr(MVP));

        // Draw horizon & photon sphere
        glUniform2f(uPosWorld, 0.0f, 0.0f);
        glUniform3f(uColorLoc, 0.35f, 0.05f, 0.05f);
        glUniform1f(uSizeLoc, 1.0f);
        glBindVertexArray(vaoCircleBH);
        glDrawArrays(GL_TRIANGLE_FAN, 0, (GLint)(circleBH.size()/3));
        glBindVertexArray(0);

        glUniform2f(uPosWorld, 0.0f, 0.0f);
        glUniform3f(uColorLoc, 0.10f, 0.10f, 0.10f);
        glBindVertexArray(vaoCirclePS);
        glDrawArrays(GL_TRIANGLE_FAN, 0, (GLint)(circlePS.size()/3));
        glBindVertexArray(0);

        // Integrate & draw based on mode
        glBindVertexArray(pointVAO);

        if(gMode == Mode::Photon){
            for(auto& ray : rays){
                if(!ray.alive) continue;

                if(ray.s.r <= 1.001*r_s){
                    ray.alive = false;
                }else{
                    State next = rk4_step(ray.s, ray.P, ray.h);
                    if(!(next.r > 0.0)){ ray.h *= 0.5; next = rk4_step(ray.s, ray.P, ray.h); }
                    ray.s = next;
                }

                if(ray.alive){
                    double x = ray.s.r * std::cos(ray.s.phi);
                    double y = ray.s.r * std::sin(ray.s.phi);
                    glUniform2f(uPosWorld, (float)x, (float)y);
                    glUniform3f(uColorLoc, ray.color.r, ray.color.g, ray.color.b);
                    glUniform1f(uSizeLoc,  ray.pointSize);
                    glDrawArrays(GL_POINTS, 0, 1);
                }
            }
        } else { // Mode::Star
            for(auto& st : stars){
                if(!st.alive) continue;

                // Simple capture: cross horizon
                if(st.s.r <= 1.001*r_s){
                    st.alive = false;
                }else{
                    // Adaptive step near BH
                    double scale = glm::clamp(st.s.r/(10.0*r_s), 0.2, 1.0);
                    double h_use = st.h * scale;
                    State next = rk4_step(st.s, st.P, h_use);
                    if(!(next.r > 0.0)){ st.h *= 0.5; next = rk4_step(st.s, st.P, st.h); }
                    st.s = next;
                }

                if(st.alive){
                    double x = st.s.r * std::cos(st.s.phi);
                    double y = st.s.r * std::sin(st.s.phi);
                    glUniform2f(uPosWorld, (float)x, (float)y);
                    glUniform3f(uColorLoc, st.color.r, st.color.g, st.color.b);
                    glUniform1f(uSizeLoc,  st.pointSize);
                    glDrawArrays(GL_POINTS, 0, 1);
                }
            }
        }

        glBindVertexArray(0);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // Cleanup
    glDeleteVertexArrays(1,&vaoCircleBH); glDeleteBuffers(1,&vboCircleBH);
    glDeleteVertexArrays(1,&vaoCirclePS); glDeleteBuffers(1,&vboCirclePS);
    glDeleteVertexArrays(1,&pointVAO);    glDeleteBuffers(1,&pointVBO);
    glDeleteProgram(prog);
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
